#!/home/yoyyii/CSE5914/project/venv/bin/python3
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from google import genai
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

app = Flask(__name__)
CORS(app)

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
        
        # Extract text from metadata (Note: you need to make sure 'text' is in metadata)
        # In your pinecone.py, you might need to add "text": chunk_text to the metadata dict
        contexts = [match['metadata']['text'] for match in results['matches'] if 'text' in match['metadata']]
        return "\n---\n".join(contexts)
    except Exception as e:
        print(f"Retrieval Error: {e}")
        return ""

# --- 3. API ENDPOINT ---
@app.route('/generate', methods=['POST'])
def generate_plan():
    data = request.json
    user_input = data.get("prompt", "")

    if not user_input:
        return jsonify({"error": "No prompt provided"}), 400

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
        # USE THIS EXACT STRING
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash", 
            contents=rag_prompt
        )
        print("Gemini response successful!")
        return jsonify({"plan": response.text})

    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}") # This will print the error in your terminal
        return jsonify({"error": str(e)}), 500
    
if __name__ == "__main__":
    app.run(port=5000, debug=True)