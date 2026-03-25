import argparse
import os
import sys
from typing import List

from dotenv import load_dotenv


def _require(name: str, value: str) -> str:
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _build_retriever(index_name: str):
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        from langchain_pinecone import PineconeVectorStore
        from pinecone import Pinecone
    except ImportError as exc:
        raise RuntimeError(
            "Missing LangChain deps. Install with:\n"
            "pip install langchain langchain-community langchain-pinecone"
        ) from exc

    pinecone_api_key = os.getenv("PINECONE_API_KEY") or os.getenv("PINE_CONE_API_KEY")
    pinecone_api_key = _require("PINECONE_API_KEY (or PINE_CONE_API_KEY)", pinecone_api_key)

    pc = Pinecone(api_key=pinecone_api_key)

    # Match ingest embedding model exactly (384 dims)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vector_store = PineconeVectorStore(index=pc.Index(index_name), embedding=embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    return retriever


def _print_docs(docs: List):
    if not docs:
        print("No documents retrieved.")
        return

    print(f"Retrieved {len(docs)} chunk(s).")
    for i, doc in enumerate(docs, start=1):
        md = doc.metadata or {}
        source = md.get("source")
        chunk_idx = md.get("chunk_index")
        full_text = md.get("text")
        preview = md.get("preview")

        print("\n" + "=" * 80)
        print(f"Chunk #{i}")
        print(f"source={source} chunk_index={chunk_idx}")

        # Validate whether full chunk text exists in metadata
        print(f"metadata_has_text={bool(full_text)}")

        # Prefer metadata['text'] if present; fallback to page_content
        chosen_text = full_text if isinstance(full_text, str) and full_text.strip() else doc.page_content

        if preview:
            print(f"preview: {preview[:200]}")

        print("text:")
        print(chosen_text[:1500])


def _optional_llm_answer(query: str, docs: List):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\nLLM step skipped: OPENAI_API_KEY not set.")
        return

    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        print("\nLLM step skipped: install langchain-openai to enable it.")
        return

    context_parts = []
    for d in docs:
        md = d.metadata or {}
        ctx = md.get("text") if md.get("text") else d.page_content
        context_parts.append(ctx)
    context = "\n\n".join(context_parts)

    prompt = (
        "Use only the provided context to answer. "
        "If context is insufficient, say so.\n\n"
        f"Query: {query}\n\n"
        f"Context:\n{context}"
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    response = llm.invoke(prompt)
    print("\n" + "=" * 80)
    print("LLM answer:")
    print(response.content)


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Validate Pinecone retrieval via LangChain")
    parser.add_argument("--query", default="topics on attention", help="Dummy query to test retrieval")
    parser.add_argument("--index", default=os.getenv("PINECONE_INDEX", "study-plan"), help="Pinecone index name")
    parser.add_argument("--k", type=int, default=5, help="Top-k retrieval")
    parser.add_argument("--with-llm", action="store_true", help="Send retrieved chunks to an LLM")
    args = parser.parse_args()

    try:
        retriever = _build_retriever(args.index)
    except Exception as exc:
        print(str(exc))
        sys.exit(1)

    # Override k if provided
    retriever.search_kwargs["k"] = args.k

    print(f"Index: {args.index}")
    print("Embedding model: sentence-transformers/all-MiniLM-L6-v2")
    print(f"Query: {args.query}")

    docs = retriever.invoke(args.query)
    _print_docs(docs)

    if args.with_llm:
        _optional_llm_answer(args.query, docs)


if __name__ == "__main__":
    main()
