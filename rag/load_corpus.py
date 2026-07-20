"""
Build (or rebuild) the RAG corpus in ChromaDB from the files in data/.

    python rag/load_corpus.py

Safe to re-run: chunk upserts are keyed by a stable id, so this just
refreshes the collections after a data/*.json edit rather than duplicating
entries.
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag.retriever import load_all, get_client  # noqa: E402


def main() -> None:
    client = get_client()
    counts = load_all(client)

    print("RAG corpus loaded:")
    for collection_name, chunk_count in counts.items():
        print(f"  {collection_name}: {chunk_count} chunks")


if __name__ == "__main__":
    main()
