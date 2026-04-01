# --- ADDITION: FastAPI imports ---
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import tempfile
# --- END ADDITION ---

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
import os
from dotenv import load_dotenv
load_dotenv()

PINECONE_API_KEY = os.getenv("PINE_CONE_API_KEY")
INDEX_NAME = "study-plan"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

# --- ADDITION: Create the FastAPI app ---
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# --- END ADDITION ---

model = SentenceTransformer("all-MiniLM-L6-v2")
pc = Pinecone(api_key=PINECONE_API_KEY)

if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)

# --- ADDITION: The entire endpoint below is new ---
@app.post("/generate-plan")
async def generate_plan(
    user_input: str = Form(...),
    files: List[UploadFile] = File([])
):
    for file in files:
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        process_pdf(tmp_path, file.filename)
        os.unlink(tmp_path)

    if user_input.strip():
        embedding = model.encode([user_input])[0]
        index.upsert([(
            f"user_input_{hash(user_input)}",
            embedding.tolist(),
            {"source": "user_input", "preview": user_input[:100]}
        )])

    return {"status": "success", "message": "Files and input uploaded to Pinecone"}
# --- END ADDITION ---


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    return " ".join(page.extract_text() for page in reader.pages if page.extract_text())

def chunk_text(text, source_name, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i:i + chunk_size]
        chunk_text = " ".join(chunk_words)
        chunk_id = f"{source_name}_chunk_{i // (chunk_size - overlap)}"
        chunks.append({
            "id": chunk_id,
            "text": chunk_text,
            "metadata": {
                "source": source_name,
                "chunk_index": i // (chunk_size - overlap),
                "text": chunk_text,
                "preview": chunk_text[:100]
            }
        })
    return chunks

# BEFORE: def process_pdf(pdf_path):
# AFTER:
def process_pdf(pdf_path, filename):  # --- ADDITION: added filename param instead of deriving from path ---
    source_name = filename.replace(".pdf", "")  # --- CHANGE: was os.path.basename(pdf_path).replace(".pdf", "") ---
    text = extract_text(pdf_path)
    chunks = chunk_text(text, source_name)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    vectors = [
        (chunks[i]["id"], embeddings[i].tolist(), chunks[i]["metadata"])
        for i in range(len(chunks))
    ]
    index.upsert(vectors=vectors, batch_size=100)
    print(f"Uploaded {len(vectors)} chunks from {source_name}")

# --- REMOVAL: the loop below was deleted since files now come from the API not a folder ---
# pdf_folder = "./data"
# for filename in os.listdir(pdf_folder):
#     if filename.endswith(".pdf"):
#         process_pdf(os.path.join(pdf_folder, filename))