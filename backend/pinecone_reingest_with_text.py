import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY") or os.getenv("PINE_CONE_API_KEY")
INDEX_NAME = "study-plan"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
DEFAULT_COURSE_FOLDERS = [
    {"course_id": "cse3461", "folder": "./data"},
    {"course_id": "cse5526", "folder": "./NeuralNetwork_data"},
    {"course_id": "cse2431", "folder": "./System2_notes"},
]
SCRIPT_DIR = Path(__file__).resolve().parent

assert PINECONE_API_KEY, "Missing PINECONE_API_KEY in .env"


def extract_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    texts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            texts.append(page_text)
    return " ".join(texts)


def normalize_text(value) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = value.replace("\x00", " ")
    value = value.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    return " ".join(value.split())


def chunk_text(
    text: str,
    source_name: str,
    namespace: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
):
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        chunk_str = normalize_text(" ".join(chunk_words))
        chunk_id = f"{source_name}_chunk_{i // step}"
        chunks.append(
            {
                "id": chunk_id,
                "text": chunk_str,
                "metadata": {
                    "course_id": namespace,
                    "source": source_name,
                    "chunk_index": i // step,
                    "preview": chunk_str[:200],
                    "text": chunk_str,
                },
            }
        )
    return chunks


def build_vectors(model, chunks, filename: str):
    texts = [chunk["text"] for chunk in chunks]

    try:
        embeddings = model.encode(texts, show_progress_bar=True)
        return [
            (chunks[i]["id"], embeddings[i].tolist(), chunks[i]["metadata"])
            for i in range(len(chunks))
        ]
    except Exception as exc:
        print(f"Batch embedding failed for {filename}: {exc}")
        print(f"Falling back to per-chunk embedding for {filename}...")

    vectors = []
    for chunk in chunks:
        try:
            embedding = model.encode(chunk["text"], show_progress_bar=False)
            vectors.append((chunk["id"], embedding.tolist(), chunk["metadata"]))
        except Exception as chunk_exc:
            chunk_idx = chunk["metadata"].get("chunk_index")
            print(f"Skipping chunk {chunk_idx} in {filename}: {chunk_exc}")

    return vectors


def resolve_input_path(input_path: str) -> Path:
    candidate = Path(input_path).expanduser()
    if candidate.is_absolute():
        return candidate
    return (SCRIPT_DIR / candidate).resolve()


def collect_pdf_paths(input_paths: list[str], recursive: bool) -> list[Path]:
    pdf_paths = []
    seen_paths = set()

    for input_path in input_paths:
        resolved_path = resolve_input_path(input_path)

        if not resolved_path.exists():
            raise FileNotFoundError(f"Path does not exist: {resolved_path}")

        if resolved_path.is_file():
            if resolved_path.suffix.lower() != ".pdf":
                raise ValueError(f"Expected a PDF file, got: {resolved_path}")
            candidates = [resolved_path]
        elif resolved_path.is_dir():
            pattern = "**/*.pdf" if recursive else "*.pdf"
            candidates = sorted(resolved_path.glob(pattern))
        else:
            raise ValueError(f"Unsupported path type: {resolved_path}")

        for pdf_path in candidates:
            normalized_path = pdf_path.resolve()
            if normalized_path not in seen_paths:
                seen_paths.add(normalized_path)
                pdf_paths.append(normalized_path)

    return pdf_paths


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Re-ingest PDF files into Pinecone. Pass one or more files/folders "
            "and the namespace they should be stored under."
        )
    )
    parser.add_argument(
        "--path",
        dest="paths",
        action="append",
        help=(
            "Path to a PDF file or a folder containing PDFs. "
            "Repeat this flag to ingest multiple locations."
        ),
    )
    parser.add_argument(
        "--namespace",
        help="Pinecone namespace to write to, for example 'old' or 'new'.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search folders passed via --path.",
    )
    parser.add_argument(
        "--use-default-courses",
        action="store_true",
        help="Use the built-in course folder mapping if no custom paths are provided.",
    )
    parser.add_argument(
        "course_ids",
        nargs="*",
        help=(
            "Optional course ids to filter the built-in mapping when "
            "--use-default-courses is enabled."
        ),
    )
    args = parser.parse_args()

    has_custom_paths = bool(args.paths)
    if has_custom_paths != bool(args.namespace):
        parser.error("`--path` and `--namespace` must be provided together.")

    if not has_custom_paths and not args.use_default_courses:
        args.use_default_courses = True

    return args


def ingest_pdf(index, model, pdf_path: Path, namespace: str):
    source_name = pdf_path.stem
    print(f"Processing {pdf_path.name} into namespace {namespace}...")

    try:
        text = normalize_text(extract_text(pdf_path))
        if not text:
            print(f"Skipping {pdf_path.name} (no extractable text).")
            return

        chunks = chunk_text(text, source_name, namespace)
        valid_chunks = [
            chunk
            for chunk in chunks
            if isinstance(chunk.get("text"), str) and chunk["text"].strip()
        ]
        if not valid_chunks:
            print(f"Skipping {pdf_path.name} (no valid text chunks).")
            return

        vectors = build_vectors(model, valid_chunks, pdf_path.name)
        if not vectors:
            print(f"Skipping {pdf_path.name} (no embeddable chunks).")
            return

        index.upsert(vectors=vectors, batch_size=100, namespace=namespace)
        print(
            f"Upserted {len(vectors)} chunks (with full text) from {source_name} "
            f"into namespace {namespace}"
        )
    except Exception as exc:
        print(f"Skipping {pdf_path.name} due to error: {exc}")


def run_default_course_ingest(index, model, selected_course_ids: set[str]):
    valid_course_ids = {course_config["course_id"] for course_config in DEFAULT_COURSE_FOLDERS}
    unknown_course_ids = sorted(selected_course_ids - valid_course_ids)
    if unknown_course_ids:
        available = ", ".join(sorted(valid_course_ids))
        unknown = ", ".join(unknown_course_ids)
        raise ValueError(f"Unknown course id(s): {unknown}. Available course ids: {available}")

    for course_config in DEFAULT_COURSE_FOLDERS:
        course_id = course_config["course_id"]
        if selected_course_ids and course_id not in selected_course_ids:
            continue

        pdf_folder = resolve_input_path(course_config["folder"])
        if not pdf_folder.is_dir():
            raise FileNotFoundError(f"Expected folder {pdf_folder}")

        print(f"Re-ingesting course {course_id} from {pdf_folder}...")
        pdf_paths = collect_pdf_paths([str(pdf_folder)], recursive=False)
        for pdf_path in pdf_paths:
            ingest_pdf(index, model, pdf_path, namespace=course_id)


def run_custom_ingest(index, model, paths: list[str], namespace: str, recursive: bool):
    pdf_paths = collect_pdf_paths(paths, recursive=recursive)
    if not pdf_paths:
        print("No PDF files found for the provided path(s).")
        return

    print(f"Ingesting {len(pdf_paths)} PDF file(s) into namespace {namespace}...")
    for pdf_path in pdf_paths:
        ingest_pdf(index, model, pdf_path, namespace=namespace)


def main():
    args = parse_args()
    model = SentenceTransformer("all-MiniLM-L6-v2")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)

    if args.paths:
        run_custom_ingest(index, model, args.paths, args.namespace.strip(), args.recursive)
        return

    selected_course_ids = {course_id.strip().lower() for course_id in args.course_ids if course_id.strip()}
    run_default_course_ingest(index, model, selected_course_ids)


if __name__ == "__main__":
    main()
