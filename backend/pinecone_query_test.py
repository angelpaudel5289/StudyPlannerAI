import argparse
import os
import sys

from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer


def require_env(name: str, value: str) -> str:
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def normalize_source_name(source: str) -> str:
    source = (source or "").strip()
    if source.lower().endswith(".pdf"):
        return source[:-4]
    return source


def print_match(index: int, match: dict):
    metadata = match.get("metadata", {}) or {}
    source = metadata.get("source", "(unknown)")
    chunk_index = metadata.get("chunk_index", "(unknown)")
    preview = metadata.get("preview") or metadata.get("text") or "(no preview available)"
    score = match.get("score", 0.0)

    print(f"\n#{index} score={score:.4f}")
    print(f"source={source}")
    print(f"chunk_index={chunk_index}")
    print("preview:")
    print(preview[:500])


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description=(
            "Query Pinecone to verify that uploaded documents were ingested "
            "into the expected namespace and are retrievable."
        )
    )
    parser.add_argument(
        "--query",
        required=True,
        help="A phrase or topic you expect to retrieve from the uploaded document.",
    )
    parser.add_argument(
        "--namespace",
        required=True,
        help="The Pinecone namespace you expect the document to be stored in.",
    )
    parser.add_argument(
        "--source",
        help=(
            "Optional source filename to verify, for example "
            "'Lec15.Attention (1).pdf'. The .pdf suffix is optional."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="How many matches to retrieve from Pinecone.",
    )
    parser.add_argument(
        "--index",
        default=os.getenv("PINECONE_INDEX", "study-plan"),
        help="Pinecone index name. Defaults to study-plan.",
    )
    parser.add_argument(
        "--show-all",
        action="store_true",
        help="Print all matches instead of only the filtered source matches.",
    )
    args = parser.parse_args()

    pinecone_api_key = os.getenv("PINECONE_API_KEY") or os.getenv("PINE_CONE_API_KEY")
    pinecone_api_key = require_env("PINECONE_API_KEY (or PINE_CONE_API_KEY)", pinecone_api_key)

    print(f"Index: {args.index}")
    print(f"Namespace: {args.namespace}")
    print(f"Query: {args.query}")
    if args.source:
        print(f"Expected source: {normalize_source_name(args.source)}")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    pc = Pinecone(api_key=pinecone_api_key)
    index = pc.Index(args.index)

    try:
        query_vector = model.encode([args.query])[0].tolist()
        results = index.query(
            vector=query_vector,
            top_k=args.top_k,
            include_metadata=True,
            namespace=args.namespace,
        )
    except Exception as exc:
        print(f"Query failed: {exc}")
        sys.exit(1)

    matches = results.get("matches", []) or []
    if not matches:
        print("\nNo matches returned.")
        print("This usually means one of these:")
        print("- the namespace is wrong")
        print("- the document was not ingested")
        print("- the query does not resemble the uploaded content closely enough")
        sys.exit(0)

    expected_source = normalize_source_name(args.source) if args.source else None
    matching_source_hits = []

    for match in matches:
        metadata = match.get("metadata", {}) or {}
        source = normalize_source_name(metadata.get("source", ""))
        if expected_source and source == expected_source:
            matching_source_hits.append(match)

    print(f"\nTotal matches returned: {len(matches)}")

    if args.show_all or not expected_source:
        print("\nAll returned matches:")
        for i, match in enumerate(matches, start=1):
            print_match(i, match)

    if expected_source:
        if matching_source_hits:
            print(
                f"\nVerification passed: found {len(matching_source_hits)} match(es) "
                f"from source '{expected_source}' in namespace '{args.namespace}'."
            )
            print("\nMatches from the expected source:")
            for i, match in enumerate(matching_source_hits, start=1):
                print_match(i, match)
        else:
            print(
                f"\nVerification failed: no returned matches came from source "
                f"'{expected_source}' in namespace '{args.namespace}'."
            )
            print("The document may be missing, in a different namespace, or not relevant to the query.")


if __name__ == "__main__":
    main()
