import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone
from pypdf import PdfReader
from docx import Document
from pptx import Presentation
from sentence_transformers import SentenceTransformer

load_dotenv()

# ---- CONFIG ----
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY") or os.getenv("PINE_CONE_API_KEY")
INDEX_NAME = "study-plan"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx"}
COURSE_FOLDERS = [
    {"course_id": "cse3461", "folder": "./data"},
    {"course_id": "cse5526", "folder": "./NeuralNetwork_data"},
    {"course_id": "cse2431", "folder": "./System2_notes"},
]

assert PINECONE_API_KEY, "Missing PINECONE_API_KEY in .env"


# ---- HELPERS ----
def extract_text_from_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    texts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            texts.append(page_text)
    return " ".join(texts)


def extract_text_from_docx(file_path: str) -> str:
    doc = Document(file_path)
    texts = []

    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            texts.append(paragraph.text.strip())

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                texts.append(row_text)

    return " ".join(texts)


def extract_text_from_pptx(file_path: str) -> str:
    prs = Presentation(file_path)
    texts = []

    for slide in prs.slides:
        slide_text = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text and shape.text.strip():
                slide_text.append(shape.text.strip())
        if slide_text:
            texts.append(" ".join(slide_text))

    return " ".join(texts)


def extract_text(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        return extract_text_from_pdf(file_path)
    if ext == ".docx":
        return extract_text_from_docx(file_path)
    if ext == ".pptx":
        return extract_text_from_pptx(file_path)

    raise ValueError(f"Unsupported file type: {ext}")


def normalize_text(value) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = value.replace("\x00", " ")
    value = value.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    return " ".join(value.split())


def chunk_text(text: str, source_name: str, course_id: str, file_name: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        chunk_str = normalize_text(" ".join(chunk_words))

        if not chunk_str:
            continue

        chunk_id = f"{source_name}_chunk_{i // step}"

        chunks.append(
            {
                "id": chunk_id,
                "text": chunk_str,
                "metadata": {
                    "course_id": course_id,
                    "source": source_name,
                    "file_name": file_name,
                    "file_url": f"/files/{quote_file_name(file_name)}",
                    "chunk_index": i // step,
                    "preview": chunk_str[:200],
                    "text": chunk_str,
                },
            }
        )
    return chunks


def quote_file_name(file_name: str) -> str:
    from urllib.parse import quote
    return quote(file_name)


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


def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)
    selected_course_ids = {arg.strip().lower() for arg in sys.argv[1:] if arg.strip()}

    if selected_course_ids:
        valid_course_ids = {course_config["course_id"] for course_config in COURSE_FOLDERS}
        unknown_course_ids = sorted(selected_course_ids - valid_course_ids)
        if unknown_course_ids:
            available = ", ".join(sorted(valid_course_ids))
            unknown = ", ".join(unknown_course_ids)
            raise ValueError(f"Unknown course id(s): {unknown}. Available course ids: {available}")

    for course_config in COURSE_FOLDERS:
        course_id = course_config["course_id"]
        folder = course_config["folder"]

        if selected_course_ids and course_id not in selected_course_ids:
            continue

        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Expected folder {folder} (relative to backend/)")

        print(f"Re-ingesting course {course_id} from {folder}...")

        for filename in sorted(os.listdir(folder)):
            ext = Path(filename).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            file_path = os.path.join(folder, filename)
            source_name = Path(filename).stem

            print(f"Processing {filename} into namespace {course_id}...")

            try:
                text = normalize_text(extract_text(file_path))
                if not text:
                    print(f"Skipping {filename} (no extractable text).")
                    continue

                chunks = chunk_text(text, source_name, course_id, filename)
                valid_chunks = [
                    chunk
                    for chunk in chunks
                    if isinstance(chunk.get("text"), str) and chunk["text"].strip()
                ]
                if not valid_chunks:
                    print(f"Skipping {filename} (no valid text chunks).")
                    continue

                vectors = build_vectors(model, valid_chunks, filename)
                if not vectors:
                    print(f"Skipping {filename} (no embeddable chunks).")
                    continue

                index.upsert(vectors=vectors, batch_size=100, namespace=course_id)
                print(
                    f"Upserted {len(vectors)} chunks (with full text) from {source_name} "
                    f"into namespace {course_id}"
                )
            except Exception as exc:
                print(f"Skipping {filename} due to error: {exc}")


if __name__ == "__main__":
    main()
