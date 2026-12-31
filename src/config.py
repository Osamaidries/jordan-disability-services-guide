"""Configuration loader using environment variables (never hardcodes secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    manifest_path: Path = PROJECT_ROOT / "data" / "sources_manifest.json"
    corpus_dir: Path = PROJECT_ROOT / "data" / "corpus"
    index_dir: Path = PROJECT_ROOT / "data" / "index"

    llm_backend: str = os.getenv("LLM_BACKEND", "huggingface_local").strip()
    hf_model_id: str = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct").strip()
    hf_use_4bit: bool = _as_bool(os.getenv("HF_USE_4BIT"), default=True)
    hf_max_new_tokens: int = int(os.getenv("HF_MAX_NEW_TOKENS", "650"))
    hf_temperature: float = float(os.getenv("HF_TEMPERATURE", "0.0"))
    hf_token: str = os.getenv("HF_TOKEN", "").strip()

    embedding_model_id: str = os.getenv(
        "EMBEDDING_MODEL_ID",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ).strip()
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "4"))
    rag_chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "900"))
    rag_chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))
    # Minimum cosine similarity (with normalized embeddings) to consider a query in-scope
    min_relevance_score: float = float(os.getenv("RAG_MIN_RELEVANCE", "0.34"))

    api_auth_token: str = os.getenv("API_AUTH_TOKEN", "").strip()
    api_host: str = os.getenv("API_HOST", "127.0.0.1").strip()
    api_port: int = int(os.getenv("API_PORT", "8000"))
    remote_api_url: str = os.getenv("REMOTE_API_URL", "http://127.0.0.1:8000").strip()

    llm_api_base: str = os.getenv("LLM_API_BASE", "").strip()
    llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
    llm_api_model: str = os.getenv("LLM_API_MODEL", "").strip()


def get_settings() -> Settings:
    """Reload settings dynamically from current environment variables."""
    return Settings(
        llm_backend=os.getenv("LLM_BACKEND", "huggingface_local").strip(),
        hf_model_id=os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-3B-Instruct").strip(),
        hf_use_4bit=_as_bool(os.getenv("HF_USE_4BIT"), default=True),
        hf_max_new_tokens=int(os.getenv("HF_MAX_NEW_TOKENS", "650")),
        hf_temperature=float(os.getenv("HF_TEMPERATURE", "0.0")),
        hf_token=os.getenv("HF_TOKEN", "").strip(),
        embedding_model_id=os.getenv(
            "EMBEDDING_MODEL_ID",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ).strip(),
        rag_top_k=int(os.getenv("RAG_TOP_K", "4")),
        rag_chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "900")),
        rag_chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "150")),
        min_relevance_score=float(os.getenv("RAG_MIN_RELEVANCE", "0.34")),
        api_auth_token=os.getenv("API_AUTH_TOKEN", "").strip(),
        api_host=os.getenv("API_HOST", "127.0.0.1").strip(),
        api_port=int(os.getenv("API_PORT", "8000")),
        remote_api_url=os.getenv("REMOTE_API_URL", "http://127.0.0.1:8000").strip(),
        llm_api_base=os.getenv("LLM_API_BASE", "").strip(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_api_model=os.getenv("LLM_API_MODEL", "").strip(),
    )
