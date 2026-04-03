#!/usr/bin/env python3

import os
from pathlib import Path
from typing import List
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from google import genai
from pinecone import Pinecone
from pydantic import BaseModel
from pypdf import PdfReader
from docx import Document
from pptx import Presentation
from sentence_transformers import SentenceTransformer

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# FILE STORAGE
# ---------------------------

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploaded_files"
DATA_DIR = BASE_DIR / "backend" / "data"

UPLOAD_DIR.mkdir(exist_ok=True)

if DATA_DIR.exists():
    app.mount("/files", StaticFiles(directory=str(DATA_DIR)), name="files")
else:
    app.mount("/files", StaticFiles(directory=str(UPLOAD_DIR)), name="files")

app.mount("/uploaded-files", StaticFiles(directory=str(UPLOAD_DIR)), name="uploaded-files")

# ---------------------------
# INITIALIZE CLIENTS
# ---------------------------

gemini_client = genai.Client(api_key=os.getenv("API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("study-plan")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx"}


# ---------------------------
# HELPERS
# ---------------------------

def normalize_text(value) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = value.replace("\x00", " ")
    value = value.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    return " ".join(value.split())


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


def chunk_text(
    text: str,
    source_name: str,
    file_name: str,
    file_url: str,
    chunk_size: int = 400,
    overlap: int = 50,
):
    words = text.split()
    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(words), step):
        chunk_words = words[i:i + chunk_size]
        chunk_str = normalize_text(" ".join(chunk_words).strip())

        if not chunk_str:
            continue

        chunk_id = f"{source_name}_chunk_{i // step}"

        chunks.append(
            {
                "id": chunk_id,
                "metadata": {
                    "source": source_name,
                    "file_name": file_name,
                    "file_url": file_url,
                    "chunk_index": i // step,
                    "text": chunk_str,
                    "preview": chunk_str[:180],
                },
            }
        )

    return chunks


def get_relevant_context(user_query: str):
    try:
        query_vector = embed_model.encode(user_query).tolist()

        results = index.query(
            vector=query_vector,
            top_k=5,
            include_metadata=True
        )

        matches = results.get("matches", [])

        sources = []
        source_ids = {}
        context_parts = []

        for match in matches:
            metadata = match.get("metadata", {})
            source_name = metadata.get("source")
            text = metadata.get("text", "")
            preview = metadata.get("preview", "")
            file_name = metadata.get("file_name")
            file_url = metadata.get("file_url")

            if not source_name or not text:
                continue

            if not file_name:
                file_name = source_name

            if not file_url and file_name:
                encoded_file_name = quote(file_name)
                file_url = f"/files/{encoded_file_name}"

            if source_name not in source_ids:
                source_id = len(sources) + 1
                source_ids[source_name] = source_id
                sources.append({
                    "id": source_id,
                    "source": source_name,
                    "file_name": file_name,
                    "file_url": file_url,
                    "preview": preview or text[:180]
                })

            source_id = source_ids[source_name]
            context_parts.append(f"[Source {source_id}: {source_name}]\n{text}")

        return {
            "context": "\n\n---\n\n".join(context_parts),
            "sources": sources
        }

    except Exception as e:
        print(f"Retrieval Error: {e}")
        return {
            "context": "",
            "sources": []
        }


# ---------------------------
# REQUEST MODEL
# ---------------------------

class GenerateRequest(BaseModel):
    prompt: str


# ---------------------------
# GENERATE
# ---------------------------

@app.post("/generate")
async def generate_plan(body: GenerateRequest):
    user_input = body.prompt.strip()

    if not user_input:
        raise HTTPException(status_code=400, detail="No prompt provided")

    retrieval_data = get_relevant_context(user_input)
    context = retrieval_data["context"]
    sources = retrieval_data["sources"]

    rag_prompt = f"""
Use only the provided context to answer the user request.

Rules:
- Give a clear, concise, helpful answer.
- Cite supporting statements inline using square brackets with the source number, like [1] or [2].
- Only use source numbers that appear in the context.
- If a sentence is supported by more than one source, you may cite multiple, like [1][2].
- Do not invent citations.
- Keep citations attached to the statements they support.
- If the context is insufficient, say so clearly.

CONTEXT:
{context}

USER REQUEST:
{user_input}
"""

    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=rag_prompt
        )

        return {
            "plan": response.text or "",
            "sources": sources
        }

    except Exception as e:
        print(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------
# INGESTION
# ---------------------------

def ingest_file(file_path: str, filename: str, file_url: str):
    text = normalize_text(extract_text(file_path))
    source_name = Path(filename).stem

    if not text:
        print(f"No extractable text found for {filename}")
        return

    chunks = chunk_text(text, source_name, filename, file_url)

    if not chunks:
        print(f"No chunks found for {source_name}")
        return

    texts = [c["metadata"]["text"] for c in chunks]
    embeddings = embed_model.encode(texts)

    vectors = [
        (c["id"], embeddings[i].tolist(), c["metadata"])
        for i, c in enumerate(chunks)
    ]

    index.upsert(vectors=vectors, batch_size=100)
    print(f"Ingested {len(vectors)} chunks from {filename}")


# ---------------------------
# UPLOAD
# ---------------------------

@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    for file in files:
        ext = Path(file.filename).suffix.lower()

        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"{file.filename} is not a supported file type"
            )

        contents = await file.read()

        safe_name = Path(file.filename).name
        save_path = UPLOAD_DIR / safe_name

        with open(save_path, "wb") as f:
            f.write(contents)

        file_url = f"/uploaded-files/{quote(safe_name)}"
        ingest_file(str(save_path), safe_name, file_url)

    return {"status": "success"}
