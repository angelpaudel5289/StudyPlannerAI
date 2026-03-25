import os
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

PINECONE_API_KEY = os.getenv("PINE_CONE_API_KEY")
INDEX_NAME = "study-plan"

model = SentenceTransformer("all-MiniLM-L6-v2")
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)

query = "topics on attention"  # change this to something you KNOW is in your docs
q_vec = model.encode([query])[0].tolist()

res = index.query(
    vector=q_vec,
    top_k=5,
    include_metadata=True
)

for i, m in enumerate(res["matches"], 1):
    md = m.get("metadata", {})
    print(f"\n#{i} score={m['score']:.4f} source={md.get('source')} chunk={md.get('chunk_index')}")
    print(md.get("preview"))