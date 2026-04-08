#!/home/yoyyii/CSE5914/project/venv/bin/python3
import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Literal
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
pc = Pinecone(api_key=os.getenv("PINE_CONE_API_KEY"))
index = pc.Index("study-plan")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# --- 2.5. LIGHTWEIGHT IN-MEMORY CONVERSATION STORE ---
# NOTE: This is intentionally in-memory. It will reset on server restart and is not shared across workers.
ConversationRole = Literal["user", "assistant"]
ConversationTurn = Dict[str, str]  # {"role": "user"|"assistant", "content": "..."}
conversation_store: Dict[str, List[ConversationTurn]] = {}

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

# --- 2. RETRIEVAL LOGIC ---
def get_relevant_context(user_query):
    """Finds the most relevant chunks from your uploaded PDFs."""
    try:
        # Convert user query to vector
        query_vector = embed_model.encode(user_query).tolist()

        # Search Pinecone
        results = index.query(
            vector=query_vector,
            top_k=3,
            include_metadata=True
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

    # Step A: Get Context from Pinecone
    context = get_relevant_context(user_input)
    print(f"Context found: {len(context)} characters")

    # Step B: Construct Prompt (system + memory + retrieval + user request)
    rag_prompt = f"""You are an AI study planner assistant. Use the conversation history and retrieved course materials to answer the user. If prior conversation changes the meaning of the new request, use that context.

Conversation history:
{formatted_history}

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
    return {"status": "success", "reset": True, "existed": existed}

# --- 4. UPLOAD ENDPOINT ---
def ingest_pdf(pdf_path, filename):
    """Extracts text from a PDF, chunks it, and upserts into Pinecone."""
    reader = PdfReader(pdf_path)
    text = " ".join(page.extract_text() for page in reader.pages if page.extract_text())
    words = text.split()
    source_name = filename.replace(".pdf", "")
    chunk_size, overlap = 400, 50
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i:i + chunk_size]
        chunk_text = " ".join(chunk_words)
        chunk_id = f"{source_name}_chunk_{i // (chunk_size - overlap)}"
        chunks.append({
            "id": chunk_id,
            "metadata": {"source": source_name, "text": chunk_text, "preview": chunk_text[:100]}
        })
    texts = [c["metadata"]["text"] for c in chunks]
    embeddings = embed_model.encode(texts)
    vectors = [(c["id"], embeddings[i].tolist(), c["metadata"]) for i, c in enumerate(chunks)]
    index.upsert(vectors=vectors, batch_size=100)
    print(f"Ingested {len(vectors)} chunks from {source_name}")

@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    for file in files:
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        try:
            ingest_pdf(tmp_path, file.filename)
        finally:
            os.unlink(tmp_path)
    return {"status": "success"}
