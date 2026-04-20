#!/usr/bin/env python3

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Literal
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

    retrieval_data = get_relevant_context(user_input)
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

Retrieved course context:
{context}

Current user request:
{user_input}
"""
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
    return {"status": "success", "reset": True, "existed": existed}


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
