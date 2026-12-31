"""Build and persist the multilingual FAISS vector index from the curated corpus."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.rag_pipeline import MultilingualRAGStore, load_curated_documents, split_documents


def main() -> int:
    settings = get_settings()
    docs = load_curated_documents(settings)
    chunks = split_documents(
        docs,
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
    )
    print(f"Loaded {len(docs)} curated official documents -> {len(chunks)} chunks.")
    print(f"Embedding model: {settings.embedding_model_id}")

    store = MultilingualRAGStore(settings)
    store.build_index(save=True)
    print(f"Saved FAISS vector store to: {settings.index_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
