from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
import os
from dotenv import load_dotenv
load_dotenv()  # loads variables from .env file into environment

# --- CONFIG ---
PINECONE_API_KEY = os.getenv("PINE_CONE_API_KEY")  # pulls api key from .env
INDEX_NAME = "study-plan"  # name of the pinecone index (like a database table)
CHUNK_SIZE = 400  # how many words per chunk
CHUNK_OVERLAP = 50  # words shared between consecutive chunks to avoid cutting off context

# --- 1. EXTRACT TEXT FROM PDF ---
def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    return " ".join(page.extract_text() for page in reader.pages if page.extract_text())  # skip pages with no text

# --- 2. CHUNK TEXT ---
def chunk_text(text, source_name, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):  # step forward by (chunk_size - overlap) each iteration
        chunk_words = words[i:i + chunk_size]
        chunk_text = " ".join(chunk_words)
        chunk_id = f"{source_name}_chunk_{i // (chunk_size - overlap)}"  # unique id per chunk e.g. "lecture1_chunk_3"
        chunks.append({
            "id": chunk_id,
            "text": chunk_text,
            "metadata": {
                "source": source_name,  # which pdf this chunk came from
                "chunk_index": i // (chunk_size - overlap),  # position of chunk within the document
                "preview": chunk_text[:100]  # first 100 chars as label
            }
        })
    return chunks

# --- 3. EMBED + UPSERT TO PINECONE ---
model = SentenceTransformer("all-MiniLM-L6-v2")  # fast, 384-dim, great for semantic search

pc = Pinecone(api_key=PINECONE_API_KEY)

if INDEX_NAME not in pc.list_indexes().names():  # only create if it doesn't already exist
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,  # must match the output size of the embedding model above
        metric="cosine",  # cosine similarity as you wanted
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)

def process_pdf(pdf_path):
    source_name = os.path.basename(pdf_path).replace(".pdf", "")  # e.g. "lecture_notes_week3"
    text = extract_text(pdf_path)
    chunks = chunk_text(text, source_name)
    
    # Embed all chunks at once (batched)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)  # converts each chunk into a 384-dim vector
    
    # Upsert to Pinecone
    vectors = [
        (chunks[i]["id"], embeddings[i].tolist(), chunks[i]["metadata"])  # (id, vector, metadata) tuple
        for i in range(len(chunks))
    ]
    index.upsert(vectors=vectors, batch_size=100)  # uploads 100 vectors at a time to avoid rate limits
    print(f"Uploaded {len(vectors)} chunks from {source_name}")

# --- RUN ON ALL PDFS IN A FOLDER ---
pdf_folder = "./data"
for filename in os.listdir(pdf_folder):
    if filename.endswith(".pdf"):
        process_pdf(os.path.join(pdf_folder, filename))