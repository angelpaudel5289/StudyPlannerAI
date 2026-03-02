import os
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

load_dotenv()

# ---- CONFIG ----
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "study-plan"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

assert PINECONE_API_KEY, "Missing PINE_CONE_API_KEY in .env"

# ---- HELPERS ----
def extract_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    texts = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            texts.append(t)
    return " ".join(texts)

def chunk_text(text: str, source_name: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        chunk_str = " ".join(chunk_words)
        chunk_id = f"{source_name}_chunk_{i // step}"
        chunks.append(
            {
                "id": chunk_id,
                "text": chunk_str,
                "metadata": {
                    "source": source_name,
                    "chunk_index": i // step,
                    "preview": chunk_str[:200],
                    "text": chunk_str,  # ✅ store FULL chunk for RAG
                },
            }
        )
    return chunks

def main():
    model = SentenceTransformer("all-MiniLM-L6-v2")  # 384-dim
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)

    pdf_folder = "./data"
    if not os.path.isdir(pdf_folder):
        raise FileNotFoundError(f"Expected folder {pdf_folder} (relative to backend/)")

    for filename in os.listdir(pdf_folder):
        if not filename.lower().endswith(".pdf"):
            continue
        pdf_path = os.path.join(pdf_folder, filename)
        source_name = os.path.basename(pdf_path).replace(".pdf", "")

        text = extract_text(pdf_path)
        if not text.strip():
            print(f"Skipping {filename} (no extractable text).")
            continue

        chunks = chunk_text(text, source_name)
        texts = [c["text"] for c in chunks]
        embeddings = model.encode(texts, show_progress_bar=True)

        vectors = [
            (chunks[i]["id"], embeddings[i].tolist(), chunks[i]["metadata"])
            for i in range(len(chunks))
        ]

        index.upsert(vectors=vectors, batch_size=100)
        print(f"Upserted {len(vectors)} chunks (with full text) from {source_name}")

if __name__ == "__main__":
    main()