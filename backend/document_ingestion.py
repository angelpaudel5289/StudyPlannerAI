from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Tuple

from docx import Document
from pptx import Presentation
from pypdf import PdfReader

if TYPE_CHECKING:
    from pinecone import Index

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx"}


def get_supported_extension(filename: str) -> str:
    extension = Path(filename or "").suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only PDF, DOCX, and PPTX files are supported.")
    return extension


def extract_pdf_text(file_path: str) -> str:
    reader = PdfReader(file_path)
    texts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            texts.append(page_text)
    return "\n".join(texts)


def extract_docx_text(file_path: str) -> str:
    document = Document(file_path)
    texts = []

    for paragraph in document.paragraphs:
        paragraph_text = paragraph.text.strip()
        if paragraph_text:
            texts.append(paragraph_text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                texts.append(" | ".join(cells))

    return "\n".join(texts)


def _extract_shape_text(shape) -> List[str]:
    texts = []

    if getattr(shape, "has_text_frame", False):
        for paragraph in shape.text_frame.paragraphs:
            paragraph_text = " ".join(run.text for run in paragraph.runs).strip()
            if paragraph_text:
                texts.append(paragraph_text)

    if hasattr(shape, "table") and shape.has_table:
        for row in shape.table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                texts.append(" | ".join(cells))

    if shape.shape_type == 6:
        for nested_shape in shape.shapes:
            texts.extend(_extract_shape_text(nested_shape))

    return texts


def extract_pptx_text(file_path: str) -> str:
    presentation = Presentation(file_path)
    texts = []

    for slide in presentation.slides:
        for shape in slide.shapes:
            texts.extend(_extract_shape_text(shape))

    return "\n".join(texts)


def extract_text_from_file(file_path: str, filename: str) -> str:
    extension = get_supported_extension(filename)
    extractors: Dict[str, Callable[[str], str]] = {
        ".pdf": extract_pdf_text,
        ".docx": extract_docx_text,
        ".pptx": extract_pptx_text,
    }
    try:
        return extractors[extension](file_path)
    except Exception as exc:
        extension_label = extension.replace(".", "").upper()
        raise ValueError(f"{filename} could not be read as a {extension_label} file.") from exc


def chunk_text(text: str, source_name: str, course_id: str) -> List[dict]:
    words = text.split()
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for i in range(0, len(words), step):
        chunk_words = words[i : i + CHUNK_SIZE]
        chunk_text_value = " ".join(chunk_words).strip()
        if not chunk_text_value:
            continue

        chunk_id = f"{source_name}_chunk_{i // step}"
        chunks.append(
            {
                "id": chunk_id,
                "metadata": {
                    "course_id": course_id,
                    "source": source_name,
                    "chunk_index": i // step,
                    "text": chunk_text_value,
                    "preview": chunk_text_value[:100],
                },
            }
        )

    return chunks


def ingest_file(file_path: str, filename: str, course_id: str, embed_model, index: Any) -> Tuple[str, int]:
    text = extract_text_from_file(file_path, filename)
    words = text.split()
    if not words:
        raise ValueError(f"{filename} does not contain any extractable text.")

    source_name = Path(filename).stem
    chunks = chunk_text(text, source_name, course_id)
    if not chunks:
        raise ValueError(f"{filename} does not contain any embeddable content.")

    texts = [chunk["metadata"]["text"] for chunk in chunks]
    embeddings = embed_model.encode(texts)
    vectors = [(chunk["id"], embeddings[i].tolist(), chunk["metadata"]) for i, chunk in enumerate(chunks)]
    index.upsert(vectors=vectors, batch_size=100, namespace=course_id)
    return source_name, len(vectors)
