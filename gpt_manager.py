#!/usr/bin/env python3

import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple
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
PRIMARY_GEMINI_MODEL = os.getenv("PRIMARY_GEMINI_MODEL", "gemini-2.5-flash")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "llama-3.3-70b-versatile").strip()
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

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


def log_event(event: str, **fields) -> None:
    serialized_fields = " ".join(f"{key}={value}" for key, value in fields.items() if value is not None)
    print(f"[{event}] {serialized_fields}".strip())


def build_request_id() -> str:
    return uuid.uuid4().hex[:8]


def summarize_error(exc: Exception) -> Tuple[Optional[str], Optional[str], str]:
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        status_code = getattr(exc, "code", None)
    status_name = getattr(exc, "status", None)
    message = str(exc).replace("\n", " ").strip()
    return status_code, status_name, message[:300]


def should_try_groq_fallback(provider: str, status_code, status_name: Optional[str], message: str) -> bool:
    if provider != "gemini":
        return False
    normalized_status = (status_name or "").upper()
    normalized_message = (message or "").upper()
    retryable_statuses = {429, 500, 502, 503, 504}
    if status_code in retryable_statuses:
        return True
    retryable_markers = ["UNAVAILABLE", "RESOURCE_EXHAUSTED", "RATE LIMIT", "INTERNAL", "TIMEOUT", "TIMED OUT", "OVERLOADED"]
    return any(marker in normalized_status or marker in normalized_message for marker in retryable_markers)


def get_model_sequence() -> List[str]:
    models = [f"gemini:{PRIMARY_GEMINI_MODEL}"]
    if GROQ_FALLBACK_MODEL:
        models.append(f"groq:{GROQ_FALLBACK_MODEL}")
    return models


def split_provider_model(model_spec: str) -> Tuple[str, str]:
    provider, model_name = model_spec.split(":", 1)
    return provider, model_name


def generate_with_groq(model_name: str, rag_prompt: str) -> str:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is not installed") from exc
    client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)
    response = client.responses.create(model=model_name, input=rag_prompt)
    return (response.output_text or "").strip()


def generate_with_fallback(rag_prompt: str, request_id: str) -> str:
    last_error = None
    for attempt, model_spec in enumerate(get_model_sequence(), start=1):
        provider, model_name = split_provider_model(model_spec)
        if provider == "groq" and last_error is not None:
            last_status_code, last_status_name, last_message = summarize_error(last_error)
            if not should_try_groq_fallback("gemini", last_status_code, last_status_name, last_message):
                log_event("llm_fallback_skipped", request_id=request_id, attempted_provider=provider, model=model_name, reason="previous_error_not_retryable")
                break
        log_event("llm_attempt", request_id=request_id, attempt=attempt, provider=provider, model=model_name)
        started_at = time.perf_counter()
        try:
            if provider == "gemini":
                response = gemini_client.models.generate_content(model=model_name, contents=rag_prompt)
                assistant_text = (response.text or "").strip()
            elif provider == "groq":
                assistant_text = generate_with_groq(model_name, rag_prompt)
            else:
                raise RuntimeError(f"Unsupported model provider: {provider}")
            duration_ms = int((time.perf_counter() - started_at) * 1000)
            log_event("llm_success", request_id=request_id, attempt=attempt, provider=provider, model=model_name, duration_ms=duration_ms, output_chars=len(assistant_text), used_fallback=str(attempt > 1).lower())
            return assistant_text
        except Exception as exc:
            duration_ms = int((time.perf_counter() - started_at) * 1000)
            status_code, status_name, message = summarize_error(exc)
            log_event("llm_failure", request_id=request_id, attempt=attempt, provider=provider, model=model_name, duration_ms=duration_ms, status=status_code, error_type=status_name, message=message)
            last_error = exc
    raise last_error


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
    request_id = build_request_id()
    request_started_at = time.perf_counter()
    session_id = (body.session_id or "").strip()
    user_input = (body.prompt or "").strip()

    if not session_id:
        raise HTTPException(status_code=400, detail="No session_id provided")
    if not user_input:
        raise HTTPException(status_code=400, detail="No prompt provided")

    history = get_conversation_history(session_id)
    formatted_history = format_history_for_prompt(history, max_turns=6)
    course_id = require_course_for_session(session_id, user_input)
    log_event("generate", request_id=request_id, session_id=session_id, namespace=course_id, prompt_chars=len(user_input), history_turns=len(history))

    retrieval_data = get_relevant_context(user_input, course_id)
    context = retrieval_data["context"]
    sources = retrieval_data["sources"]

    rag_prompt = f"""You are an AI study planner assistant. Use the conversation history and retrieved course materials to answer the user.

Rules:
- Always start with a single # title summarizing the topic.
- Use ## for major sections and ### for subsections. Never put content on the same line as a header — content always goes on the next line beneath it.
- Use bullet points or numbered lists for content under each heading. Never return a wall of unbroken text.
- Indent supporting detail under the relevant heading — keep each section focused and scannable.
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
        assistant_text = generate_with_fallback(rag_prompt, request_id)

        append_to_conversation(session_id, "user", user_input)
        append_to_conversation(session_id, "assistant", assistant_text)

        total_duration_ms = int((time.perf_counter() - request_started_at) * 1000)
        log_event("generate_complete", request_id=request_id, namespace=course_id, duration_ms=total_duration_ms)

        return {"plan": assistant_text, "sources": sources}

    except Exception as e:
        status_code, status_name, message = summarize_error(e)
        total_duration_ms = int((time.perf_counter() - request_started_at) * 1000)
        log_event("generate_failed", request_id=request_id, namespace=course_id, duration_ms=total_duration_ms, status=status_code, error_type=status_name, message=message)
        if status_code == 503 or "503" in str(message) or "UNAVAILABLE" in str(message).upper():
            raise HTTPException(status_code=503, detail="The study planner is busy right now. Please try again in a moment.")
        raise HTTPException(status_code=500, detail="We couldn't generate a study plan right now. Please try again.")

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
