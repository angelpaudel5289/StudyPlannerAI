#!/home/yoyyii/CSE5914/project/venv/bin/python3
import os
import tempfile
import time
import uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Literal, Optional, Tuple
from dotenv import load_dotenv
from google import genai
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 1. INITIALIZE CLIENTS ---
# Gemini
gemini_client = genai.Client(api_key=os.getenv("API_KEY"))
PRIMARY_GEMINI_MODEL = os.getenv("PRIMARY_GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_FALLBACK_MODEL = os.getenv("OPENAI_FALLBACK_MODEL", "gpt-4o-mini").strip()
OPENAI_API_KEY = (os.getenv("OPENAI_API_KEY") or "").strip()

# Pinecone & Embedding Model
pc = Pinecone(api_key=os.getenv("PINE_CONE_API_KEY") or os.getenv("PINECONE_API_KEY"))
index = pc.Index("study-plan")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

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


def should_try_openai_fallback(provider: str, status_code, status_name: Optional[str], message: str) -> bool:
    if provider != "gemini":
        return False

    normalized_status = (status_name or "").upper()
    normalized_message = (message or "").upper()
    retryable_statuses = {429, 500, 502, 503, 504}

    if status_code in retryable_statuses:
        return True

    retryable_markers = [
        "UNAVAILABLE",
        "RESOURCE_EXHAUSTED",
        "RATE LIMIT",
        "INTERNAL",
        "TIMEOUT",
        "TIMED OUT",
        "OVERLOADED",
    ]
    return any(marker in normalized_status or marker in normalized_message for marker in retryable_markers)


def get_model_sequence() -> List[str]:
    models = [f"gemini:{PRIMARY_GEMINI_MODEL}"]
    if OPENAI_FALLBACK_MODEL:
        models.append(f"openai:{OPENAI_FALLBACK_MODEL}")
    return models


def split_provider_model(model_spec: str) -> Tuple[str, str]:
    provider, model_name = model_spec.split(":", 1)
    return provider, model_name


def generate_with_openai(model_name: str, rag_prompt: str) -> str:
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is not installed") from exc

    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.responses.create(
        model=model_name,
        input=rag_prompt,
    )
    return (response.output_text or "").strip()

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
def get_relevant_context(user_query: str, course_id: str, request_id: str):
    """Finds the most relevant chunks from your uploaded PDFs."""
    try:
        # Convert user query to vector
        query_vector = embed_model.encode(user_query).tolist()

        # Search Pinecone
        results = index.query(
            vector=query_vector,
            top_k=3,
            include_metadata=True,
            namespace=course_id,
        )

        contexts = [match['metadata']['text'] for match in results['matches'] if 'text' in match['metadata']]
        context_text = "\n---\n".join(contexts)
        log_event(
            "retrieve",
            request_id=request_id,
            namespace=course_id,
            top_k=3,
            matches=len(results.get("matches", [])),
            context_chars=len(context_text),
        )
        return context_text
    except Exception as e:
        status_code, status_name, message = summarize_error(e)
        log_event(
            "retrieve_error",
            request_id=request_id,
            namespace=course_id,
            status=status_code,
            error_type=status_name,
            message=message,
        )
        return ""


def generate_with_fallback(rag_prompt: str, request_id: str) -> str:
    last_error = None

    for attempt, model_spec in enumerate(get_model_sequence(), start=1):
        provider, model_name = split_provider_model(model_spec)
        if provider == "openai" and last_error is not None:
            last_status_code, last_status_name, last_message = summarize_error(last_error)
            if not should_try_openai_fallback("gemini", last_status_code, last_status_name, last_message):
                log_event(
                    "llm_fallback_skipped",
                    request_id=request_id,
                    attempted_provider=provider,
                    model=model_name,
                    reason="previous_error_not_retryable",
                )
                break

        log_event(
            "llm_attempt",
            request_id=request_id,
            attempt=attempt,
            provider=provider,
            model=model_name,
        )
        started_at = time.perf_counter()

        try:
            if provider == "gemini":
                response = gemini_client.models.generate_content(
                    model=model_name,
                    contents=rag_prompt,
                )
                assistant_text = (response.text or "").strip()
            elif provider == "openai":
                assistant_text = generate_with_openai(model_name, rag_prompt)
            else:
                raise RuntimeError(f"Unsupported model provider: {provider}")

            duration_ms = int((time.perf_counter() - started_at) * 1000)
            log_event(
                "llm_success",
                request_id=request_id,
                attempt=attempt,
                provider=provider,
                model=model_name,
                duration_ms=duration_ms,
                output_chars=len(assistant_text),
                used_fallback=str(attempt > 1).lower(),
            )
            return assistant_text
        except Exception as exc:
            duration_ms = int((time.perf_counter() - started_at) * 1000)
            status_code, status_name, message = summarize_error(exc)
            log_event(
                "llm_failure",
                request_id=request_id,
                attempt=attempt,
                provider=provider,
                model=model_name,
                duration_ms=duration_ms,
                status=status_code,
                error_type=status_name,
                message=message,
            )
            last_error = exc

    raise last_error

# --- 3. GENERATE ENDPOINT ---
class GenerateRequest(BaseModel):
    prompt: str
    session_id: str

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

    # Step 0: Get recent conversation memory
    history = get_conversation_history(session_id)
    formatted_history = format_history_for_prompt(history, max_turns=6)
    course_id = require_course_for_session(session_id, user_input)
    log_event(
        "generate",
        request_id=request_id,
        session_id=session_id,
        namespace=course_id,
        prompt_chars=len(user_input),
        history_turns=len(history),
    )

    # Step A: Get Context from Pinecone
    context = get_relevant_context(user_input, course_id, request_id)

    # Step B: Construct Prompt (system + memory + retrieval + user request)
    rag_prompt = f"""You are an AI study planner assistant. Use the conversation history and retrieved course materials to answer the user. If prior conversation changes the meaning of the new request, use that context.

Conversation history:
{formatted_history}

Active course namespace:
{course_id}

Retrieved course context:
{context}

Current user request:
{user_input}

Return a helpful response.
"""

    try:
        assistant_text = generate_with_fallback(rag_prompt, request_id)

        # Step C: Persist turns to session memory
        append_to_conversation(session_id, "user", user_input)
        append_to_conversation(session_id, "assistant", assistant_text)

        total_duration_ms = int((time.perf_counter() - request_started_at) * 1000)
        log_event(
            "generate_complete",
            request_id=request_id,
            namespace=course_id,
            duration_ms=total_duration_ms,
        )

        return {"plan": assistant_text}

    except Exception as e:
        status_code, status_name, message = summarize_error(e)
        total_duration_ms = int((time.perf_counter() - request_started_at) * 1000)
        log_event(
            "generate_failed",
            request_id=request_id,
            namespace=course_id,
            duration_ms=total_duration_ms,
            status=status_code,
            error_type=status_name,
            message=message,
        )
        if status_code == 503 or "503" in message or "UNAVAILABLE" in message:
            raise HTTPException(
                status_code=503,
                detail="The study planner is busy right now. Please try again in a moment.",
            )
        raise HTTPException(status_code=500, detail="We couldn't generate a study plan right now. Please try again.")

# --- 3.5 RESET SESSION ENDPOINT ---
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

# --- 4. UPLOAD ENDPOINT ---
def ingest_pdf(pdf_path: str, filename: str, course_id: str):
    """Extracts text from a PDF, chunks it, and upserts into Pinecone."""
    reader = PdfReader(pdf_path)
    text = " ".join(page.extract_text() for page in reader.pages if page.extract_text())
    words = text.split()
    source_name = filename.replace(".pdf", "")
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP
    for i in range(0, len(words), step):
        chunk_words = words[i:i + CHUNK_SIZE]
        chunk_text = " ".join(chunk_words)
        chunk_id = f"{source_name}_chunk_{i // step}"
        chunks.append({
            "id": chunk_id,
            "metadata": {
                "course_id": course_id,
                "source": source_name,
                "chunk_index": i // step,
                "text": chunk_text,
                "preview": chunk_text[:100],
            }
        })
    texts = [c["metadata"]["text"] for c in chunks]
    embeddings = embed_model.encode(texts)
    vectors = [(c["id"], embeddings[i].tolist(), c["metadata"]) for i, c in enumerate(chunks)]
    index.upsert(vectors=vectors, batch_size=100, namespace=course_id)
    print(f"Ingested {len(vectors)} chunks from {source_name} into namespace {course_id}")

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
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        try:
            ingest_pdf(tmp_path, file.filename, course_id)
        finally:
            os.unlink(tmp_path)
    return {"status": "success", "course_id": course_id}
