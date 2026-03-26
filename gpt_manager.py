#!/home/yoyyii/CSE5914/project/venv/bin/python3
import os
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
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

@app.post("/generate")
async def generate_plan(body: GenerateRequest):
    user_input = body.prompt.strip()

    if not user_input:
        raise HTTPException(status_code=400, detail="No prompt provided")

    print(f"--- Processing request: {user_input[:50]}... ---")

    # Step A: Get Context from Pinecone
    context = get_relevant_context(user_input)
    print(f"Context found: {len(context)} characters")

    # Step B: Construct RAG Prompt
    rag_prompt = f"""
    Use the following context to answer the user request.
    CONTEXT: {context}
    USER REQUEST: {user_input}
    """

    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=rag_prompt
        )
        print("Gemini response successful!")
        return {"plan": response.text}

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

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
