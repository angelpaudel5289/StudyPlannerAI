#!/usr/bin/env python3

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Literal, Optional
from urllib.parse import quote
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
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
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY") or os.getenv("PINE_CONE_API_KEY"))
index = pc.Index("study-plan")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx"}

COURSE_KEYWORDS = {
    "cse3461": [
        "cse3461",
        "cse 3461",
        "computer networking",
        "networking",
        "application layer",
        "transport layer",
        "network layer",
        "link layer",
        "physical layer",
        "wireless",
        "mobile networks",
        "security in computer networks",
    ],
    "cse5526": [
        "cse5526",
        "cse 5526",
        "neural network",
        "neural networks",
        "machine learning",
        "perceptron",
        "gradient descent",
        "cnn",
        "cnns",
        "rnn",
        "rnns",
        "attention",
        "ssl",
        "contrastive",
    ],
    "cse2431": [
        "cse2431",
        "cse 2431",
        "systems ii",
        "system ii",
        "operating systems",
        "os",
        "process",
        "processes",
        "cpu scheduling",
        "threads",
        "virtual memory",
        "paging",
        "memory hierarchy",
        "concurrency",
        "io",
        "file system",
        "midterm review",
        "final review",
    ],
}

COURSE_DISPLAY_NAMES = {
    "cse3461": "CSE 3461",
    "cse5526": "CSE 5526",
    "cse2431": "CSE 2431",
}

# --- 2.5. LIGHTWEIGHT IN-MEMORY CONVERSATION STORE ---
# NOTE: This is intentionally in-memory. It will reset on server restart and is not shared across workers.
ConversationRole = Literal["user", "assistant"]
ConversationTurn = Dict[str, str]  # {"role": "user"|"assistant", "content": "..."}
conversation_store: Dict[str, List[ConversationTurn]] = {}
session_course_store: Dict[str, str] = {}

def get_conversation_history(session_id: str) -> List[ConversationTurn]:
    return conversation_store.get(session_id, [])

def append_to_conversation(session_id: str, role: ConversationRole, content: str) -> None:
    if not session_id:
        return
    if role not in ("user", "assistant"):
        return
    conversation_store.setdefault(session_id, []).append({"role": role, "content": content})

def format_history_for_prompt(history: List[ConversationTurn], max_turns: int = 6) -> str:
    if not history:
        return "(no prior conversation)"

    recent = history[-max_turns:]
    lines: List[str] = []
    for turn in recent:
        role = turn.get("role", "")
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            lines.append(f"User: {content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")
        else:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "(no prior conversation)"


def infer_course_from_text(user_text: str) -> Optional[str]:
    normalized = (user_text or "").strip().lower()
    if not normalized:
        return None

    scores = {course_id: 0 for course_id in COURSE_KEYWORDS}
    for course_id, keywords in COURSE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in normalized:
                scores[course_id] += 1

    best_course = None
    best_score = 0
    tie = False
    for course_id, score in scores.items():
        if score > best_score:
            best_course = course_id
            best_score = score
            tie = False
        elif score > 0 and score == best_score:
            tie = True

    if best_score == 0 or tie:
        return None
    return best_course


def resolve_course_for_session(session_id: str, user_text: str) -> Optional[str]:
    inferred_course = infer_course_from_text(user_text)
    if inferred_course:
        previous_course = session_course_store.get(session_id)
        # Reset cross-course chat memory when the user clearly switches classes.
        if previous_course and previous_course != inferred_course:
            conversation_store.pop(session_id, None)
        session_course_store[session_id] = inferred_course
        return inferred_course
    return session_course_store.get(session_id)


def require_course_for_session(session_id: str, user_text: str) -> str:
    course_id = resolve_course_for_session(session_id, user_text)
    if course_id:
        return course_id

    available_courses = ", ".join(COURSE_DISPLAY_NAMES.values())
    raise HTTPException(
        status_code=400,
        detail=f"Please specify a course in your prompt. Available courses: {available_courses}.",
    )

# --- 2. RETRIEVAL LOGIC ---
def get_relevant_context(user_query: str, course_id: str):
    """Finds the most relevant chunks from your uploaded PDFs."""
    try:
        query_vector = embed_model.encode(user_query).tolist()

        results = index.query(
            vector=query_vector,
            top_k=5,
            include_metadata=True,
            namespace=course_id,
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
    session_id: str


# ---------------------------
# GENERATE
# ---------------------------

@app.post("/generate")
async def generate_plan(body: GenerateRequest):
    session_id = (body.session_id or "").strip()
    user_input = (body.prompt or "").strip()

    if not session_id:
        raise HTTPException(status_code=400, detail="No session_id provided")
    if not user_input:
        raise HTTPException(status_code=400, detail="No prompt provided")

    print(f"--- Processing request: {user_input[:50]}... ---")

    history = get_conversation_history(session_id)
    formatted_history = format_history_for_prompt(history, max_turns=6)
    course_id = require_course_for_session(session_id, user_input)
    print(f"Using namespace: {course_id}")

    retrieval_data = get_relevant_context(user_input, course_id)
    context = retrieval_data["context"]
    sources = retrieval_data["sources"]
    print(f"Context found: {len(context)} characters")

    rag_prompt = f"""You are an AI study planner assistant. Use the conversation history and retrieved course materials to answer the user.

Rules:
- Cite supporting statements inline like [1] or [2].
- Only use source numbers that appear in the context.
- Do not invent citations.
- If the context is insufficient, say so clearly.

Conversation history:
{formatted_history}

Active course namespace:
{course_id}

Retrieved course context:
{context}

Current user request:
{user_input}
"""

    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=rag_prompt
        )
        print("Gemini response successful!")
        assistant_text = (response.text or "").strip()

        append_to_conversation(session_id, "user", user_input)
        append_to_conversation(session_id, "assistant", assistant_text)

        return {"plan": assistant_text, "sources": sources}

    except Exception as e:
        print(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ---------------------------
# RESET SESSION
# ---------------------------

class ResetSessionRequest(BaseModel):
    session_id: str

@app.post("/reset_session")
async def reset_session(body: ResetSessionRequest):
    session_id = (body.session_id or "").strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="No session_id provided")
    existed = session_id in conversation_store
    conversation_store.pop(session_id, None)
    session_course_store.pop(session_id, None)
    return {"status": "success", "reset": True, "existed": existed}


# ---------------------------
# INGESTION HELPERS
# ---------------------------

def _normalize_text(value) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = value.replace("\x00", " ")
    value = value.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    return " ".join(value.split())


def _extract_text(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(file_path)
        texts = [page.extract_text() for page in reader.pages if page.extract_text()]
        return " ".join(texts)
    if ext == ".docx":
        doc = Document(file_path)
        texts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_text:
                    texts.append(row_text)
        return " ".join(texts)
    if ext == ".pptx":
        prs = Presentation(file_path)
        texts = []
        for slide in prs.slides:
            slide_text = [
                shape.text.strip()
                for shape in slide.shapes
                if hasattr(shape, "text") and shape.text and shape.text.strip()
            ]
            if slide_text:
                texts.append(" ".join(slide_text))
        return " ".join(texts)
    raise ValueError(f"Unsupported file type: {ext}")


def ingest_file(file_path: str, filename: str, file_url: str, course_id: str):
    text = _normalize_text(_extract_text(file_path))
    source_name = Path(filename).stem

    if not text:
        print(f"No extractable text found for {filename}")
        return

    words = text.split()
    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunks = []
    for i in range(0, len(words), step):
        chunk_str = _normalize_text(" ".join(words[i : i + CHUNK_SIZE]))
        if not chunk_str:
            continue
        chunk_id = f"{source_name}_chunk_{i // step}"
        chunks.append({
            "id": chunk_id,
            "text": chunk_str,
            "metadata": {
                "course_id": course_id,
                "source": source_name,
                "file_name": filename,
                "file_url": file_url,
                "chunk_index": i // step,
                "preview": chunk_str[:200],
                "text": chunk_str,
            },
        })

    if not chunks:
        print(f"No chunks found for {source_name}")
        return

    texts = [c["metadata"]["text"] for c in chunks]
    embeddings = embed_model.encode(texts)
    vectors = [(c["id"], embeddings[i].tolist(), c["metadata"]) for i, c in enumerate(chunks)]

    index.upsert(vectors=vectors, batch_size=100, namespace=course_id)
    print(f"Ingested {len(vectors)} chunks from {filename} into namespace {course_id}")


# ---------------------------
# UPLOAD
# ---------------------------

@app.post("/upload")
async def upload_files(
    files: List[UploadFile] = File(...),
    session_id: str = Form(...),
    course_hint: str = Form(""),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    session_id = (session_id or "").strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="No session_id provided")

    course_id = require_course_for_session(session_id, course_hint)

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
        ingest_file(str(save_path), safe_name, file_url, course_id)

    return {"status": "success", "course_id": course_id}
