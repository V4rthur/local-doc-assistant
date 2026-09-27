"""Find snippets in indexed docs matching a topic. Uses the actual chunks
you built the index from, so what this returns is what retrieval CAN see."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.indexing.vector_store import VectorStore


def main():
    if len(sys.argv) < 3:
        print("Usage: python scripts/find_topic.py <filename_substring> <search_text>")
        print("Example: python scripts/find_topic.py 28.10.2022 'ortiqcha ish'")
        sys.exit(1)

    filename_match = sys.argv[1]
    search_text = sys.argv[2].lower()

    store = VectorStore()
    raw = store._collection.get(include=["metadatas", "documents"])

    hits = []
    for meta, doc in zip(raw["metadatas"], raw["documents"]):
        if filename_match in meta.get("filename", ""):
            if search_text in doc.lower():
                hits.append((meta, doc))

    print(f"Found {len(hits)} chunks in {filename_match} containing '{search_text}':\n")
    for i, (meta, doc) in enumerate(hits[:5], 1):
        print(f"--- Hit {i} (page {meta.get('page', '?')}, label «{meta.get('article_label', '-')}») ---")
        print(doc[:500])
        print()


if __name__ == "__main__":
    main()