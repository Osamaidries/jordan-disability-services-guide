"""Multilingual FAISS RAG pipeline aligned with the supplied course notebooks.

Builds on `Lecture_3_RAG.ipynb` and `update-rag.ipynb` (PyPDFLoader, LangChain
text splitters, HuggingFaceEmbeddings, FAISS) with two documented upgrades for
Jordan's bilingual Arabic/English public-services domain:
1. Multilingual Sentence-Transformers embeddings (`paraphrase-multilingual-MiniLM-L12-v2`)
   instead of English-only `all-MiniLM-L6-v2`.
2. `RecursiveCharacterTextSplitter` + normalized cosine relevance gating to
   preserve Arabic/English legal articles and abstain reliably on out-of-scope queries.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import Settings, get_settings


def load_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    path = manifest_path or get_settings().manifest_path
    return json.loads(path.read_text(encoding="utf-8"))


def load_curated_documents(settings: Settings | None = None) -> list[Document]:
    """Load all curated official Markdown documents with verified manifest metadata."""
    cfg = settings or get_settings()
    manifest = load_manifest(cfg.manifest_path)
    docs: list[Document] = []

    for entry in manifest["documents"]:
        doc_path = cfg.corpus_dir / entry["filename"]
        if not doc_path.exists():
            raise FileNotFoundError(f"Curated corpus file missing: {doc_path}")
        content = doc_path.read_text(encoding="utf-8").strip()
        metadata = {
            "doc_id": entry["doc_id"],
            "service_id": entry["service_id"],
            "title_en": entry["title_en"],
            "title_ar": entry["title_ar"],
            "agency_en": entry["agency_en"],
            "agency_ar": entry["agency_ar"],
            "language": entry["language"],
            "source_url": entry["source_url"],
            "secondary_url": entry.get("secondary_url", ""),
            "document_date": entry["document_date"],
            "checked_date": entry["checked_date"],
            "status": entry["status"],
            "conflict_group": entry.get("conflict_group") or "",
            "conflict_note_en": entry.get("conflict_note_en", ""),
            "conflict_note_ar": entry.get("conflict_note_ar", ""),
            "filename": entry["filename"],
        }
        docs.append(Document(page_content=content, metadata=metadata))
    return docs


def load_clean_pdf_document(pdf_path: Path, metadata: dict[str, Any]) -> list[Document]:
    """Optional PyPDFLoader helper (from update-rag.ipynb) for clean Unicode PDFs.

    Note: Legacy-encoded Arabic Gazette PDFs (such as the 2023 Civil Health Insurance
    PDF) should be visually verified before ingestion so garbled glyphs do not degrade
    retrieval quality.
    """
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    for page in pages:
        page.metadata.update(metadata)
    return pages


def split_documents(
    documents: list[Document],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split official documents while preserving Arabic/English headings and articles."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", "، ", " "],
    )
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
        # Prefix lightweight bilingual header so retrieval matches both Arabic & English queries
        title_en = chunk.metadata.get("title_en", "")
        title_ar = chunk.metadata.get("title_ar", "")
        doc_id = chunk.metadata.get("doc_id", "")
        if not chunk.page_content.startswith(f"[{doc_id}]"):
            chunk.page_content = f"[{doc_id}] {title_en} | {title_ar}\n{chunk.page_content}"
    return chunks


class MultilingualRAGStore:
    """FAISS vector index with normalized cosine similarity and hybrid lexical boost."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.settings.embedding_model_id,
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vectordb: FAISS | None = None
        self.manifest = load_manifest(self.settings.manifest_path)

    def build_index(self, save: bool = True) -> FAISS:
        docs = load_curated_documents(self.settings)
        chunks = split_documents(
            docs,
            chunk_size=self.settings.rag_chunk_size,
            chunk_overlap=self.settings.rag_chunk_overlap,
        )
        self.vectordb = FAISS.from_documents(chunks, self.embeddings)
        if save:
            self.settings.index_dir.mkdir(parents=True, exist_ok=True)
            self.vectordb.save_local(str(self.settings.index_dir))
        return self.vectordb

    def load_or_build(self, force_rebuild: bool = False) -> FAISS:
        index_file = self.settings.index_dir / "index.faiss"
        if not force_rebuild and index_file.exists():
            self.vectordb = FAISS.load_local(
                str(self.settings.index_dir),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            return self.vectordb
        return self.build_index(save=True)

    @staticmethod
    def _l2_to_cosine(distance: float) -> float:
        """Convert squared L2 distance of unit-normalized vectors into cosine similarity."""
        # FAISS IndexFlatL2 returns squared Euclidean distance ||a - b||^2 = 2 - 2*cos(a,b)
        sim = 1.0 - (distance / 2.0)
        return max(0.0, min(1.0, float(sim)))

    @staticmethod
    def _normalize_arabic(text: str) -> str:
        text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
        text = re.sub(r"[إأآا]", "ا", text)
        text = text.replace("ى", "ي").replace("ة", "ه")
        return text.lower()

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        service_filter: str | None = None,
    ) -> list[tuple[Document, float]]:
        """Retrieve top-k chunks with cosine similarity scores (0.0 to 1.0)."""
        if self.vectordb is None:
            self.load_or_build()
        assert self.vectordb is not None

        top_k = k or self.settings.rag_top_k
        fetch_k = max(top_k * 3, 12)
        raw_hits = self.vectordb.similarity_search_with_score(query, k=fetch_k)

        query_norm = self._normalize_arabic(query)
        query_terms = {
            tok for tok in re.findall(r"[\w\u0600-\u06FF]{3,}", query_norm)
            if tok not in {"what", "when", "where", "which", "about", "jordan", "with", "from", "that", "this", "هل", "كيف", "متى", "أين", "على", "في", "من", "إلى", "عن", "ما", "هي", "هو"}
        }

        scored: list[tuple[Document, float, float]] = []
        for doc, l2_dist in raw_hits:
            if service_filter and doc.metadata.get("service_id") != service_filter:
                continue
            cos_sim = self._l2_to_cosine(float(l2_dist))
            # Gentle lexical tie-breaker for exact legal terms, codes, or agency names
            content_norm = self._normalize_arabic(doc.page_content)
            overlap = sum(1 for t in query_terms if t in content_norm)
            lexical_bonus = min(0.08, 0.02 * overlap)
            # Slight preference for current official documents over partially_superseded ones
            freshness_bonus = 0.02 if doc.metadata.get("status") == "current" else 0.0
            rank_score = cos_sim + lexical_bonus + freshness_bonus
            scored.append((doc, cos_sim, rank_score))

        scored.sort(key=lambda item: item[2], reverse=True)

        # Ensure diversity across doc_ids while keeping best passages first
        selected: list[tuple[Document, float]] = []
        doc_counts: dict[str, int] = {}
        for doc, cos_sim, _ in scored:
            doc_id = str(doc.metadata.get("doc_id", ""))
            if doc_counts.get(doc_id, 0) >= 2:
                continue
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            selected.append((doc, round(cos_sim, 4)))
            if len(selected) >= top_k:
                break
        return selected
