#!/home/yoyyii/CSE5914/project/venv/bin/python3
import os
import tempfile
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Literal, Optional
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
        return "\n---\n".join(contexts)
    except Exception as e:
        print(f"Retrieval Error: {e}")
        return ""

# --- 3. GENERATE ENDPOINT ---
class GenerateRequest(BaseModel):
    prompt: str
    session_id: str

@app.post("/generate")
async def generate_plan(body: GenerateRequest):
    session_id = (body.session_id or "").strip()
    user_input = (body.prompt or "").strip()

    if not session_id:
        raise HTTPException(status_code=400, detail="No session_id provided")
    if not user_input:
        raise HTTPException(status_code=400, detail="No prompt provided")

    print(f"--- Processing request: {user_input[:50]}... ---")

    # Step 0: Get recent conversation memory
    history = get_conversation_history(session_id)
    formatted_history = format_history_for_prompt(history, max_turns=6)
    course_id = require_course_for_session(session_id, user_input)
    print(f"Using namespace: {course_id}")

    # Step A: Get Context from Pinecone
    context = get_relevant_context(user_input, course_id)
    print(f"Context found: {len(context)} characters")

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
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=rag_prompt
        )
        print("Gemini response successful!")
        assistant_text = (response.text or "").strip()

        # Step C: Persist turns to session memory
        append_to_conversation(session_id, "user", user_input)
        append_to_conversation(session_id, "assistant", assistant_text)

        return {"plan": assistant_text}

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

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
