"""End-to-end Jordan Public Services Guide orchestrator.

Combines:
1. Privacy & PII sanitization (`src/safety.py`)
2. Multilingual FAISS retrieval with cosine relevance gating (`src/rag_pipeline.py`)
3. Cross-document conflict & freshness detection (`src/conflict_checker.py`)
4. LangChain `PromptTemplate` + LLM + `PydanticOutputParser` (`src/prompts.py`, `src/schemas.py`)
5. Verified citation binding against manifest metadata (prevents fabricated URLs!)
"""

from __future__ import annotations

from typing import Literal

from langchain_core.documents import Document

from src.config import Settings, get_settings
from src.conflict_checker import detect_source_conflicts
from src.llm_backends import create_llm_backend, synthesize_extractive_answer
from src.prompts import build_guide_prompt, format_retrieved_context
from src.rag_pipeline import MultilingualRAGStore
from src.safety import check_and_sanitize_query, get_information_only_disclaimer
from src.schemas import (
    LLMServiceAnswer,
    ServiceGuideResponse,
    SourceCitation,
    build_pydantic_parser,
    parse_llm_structured_output,
)


class JordanServiceGuide:
    """Grounded bilingual RAG assistant for Jordan disability public services."""

    def __init__(
        self,
        settings: Settings | None = None,
        rag_store: MultilingualRAGStore | None = None,
        backend_override: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if backend_override:
            # Build modified settings instance with requested backend
            self.settings = Settings(
                **{
                    **self.settings.__dict__,
                    "llm_backend": backend_override,
                }
            )
        self.rag = rag_store or MultilingualRAGStore(self.settings)
        self.rag.load_or_build()

        self.prompt = build_guide_prompt()
        self.parser = build_pydantic_parser()
        self.llm, self.mode_name, self.model_label = create_llm_backend(self.settings)

        # Index manifest documents by doc_id for strict citation verification
        self._manifest_by_id = {
            doc["doc_id"]: doc for doc in self.rag.manifest["documents"]
        }

    def list_services(self) -> list[dict[str, str]]:
        return list(self.rag.manifest["services"])

    def list_sources(self) -> list[dict[str, object]]:
        return list(self.rag.manifest["documents"])

    def _build_verified_citations(
        self,
        cited_doc_ids: list[str],
        retrieved_hits: list[tuple[Document, float]],
        language: Literal["ar", "en"],
    ) -> list[SourceCitation]:
        """Bind every citation strictly to verified manifest URLs, dates, and retrieved excerpts."""
        excerpt_by_doc: dict[str, str] = {}
        retrieved_ids: list[str] = []
        for doc, _ in retrieved_hits:
            did = str(doc.metadata.get("doc_id", ""))
            if did:
                if did not in retrieved_ids:
                    retrieved_ids.append(did)
                if did not in excerpt_by_doc:
                    lines = [ln.strip() for ln in doc.page_content.splitlines() if ln.strip()]
                    # Drop the synthetic [doc_id] header line when displaying quote
                    body = " ".join(lines[1:] if len(lines) > 1 else lines)
                    excerpt_by_doc[did] = body[:320] + ("..." if len(body) > 320 else "")

        # Keep only doc_ids that were actually retrieved AND exist in manifest
        valid_ids = [did for did in cited_doc_ids if did in excerpt_by_doc and did in self._manifest_by_id]
        # Ensure the #1 highest-relevance retrieved document is always cited when answering
        if retrieved_ids and retrieved_ids[0] in self._manifest_by_id and retrieved_ids[0] not in valid_ids:
            valid_ids.insert(0, retrieved_ids[0])
        if not valid_ids:
            valid_ids = [did for did in retrieved_ids[:3] if did in self._manifest_by_id]

        citations: list[SourceCitation] = []
        for did in dict.fromkeys(valid_ids):
            entry = self._manifest_by_id[did]
            citations.append(
                SourceCitation(
                    doc_id=did,
                    title=entry["title_ar"] if language == "ar" else entry["title_en"],
                    agency=entry["agency_ar"] if language == "ar" else entry["agency_en"],
                    source_url=entry["source_url"],
                    document_date=entry["document_date"],
                    checked_date=entry["checked_date"],
                    status=entry["status"],
                    evidence_excerpt=excerpt_by_doc.get(did, ""),
                )
            )
        return citations

    def _build_out_of_scope_response(
        self,
        language: Literal["ar", "en"],
        privacy_warning: str | None,
        top_score: float,
    ) -> ServiceGuideResponse:
        if language == "ar":
            summary = (
                "لم أجد معلومات تغطي هذا السؤال ضمن المصادر الرسمية الموثقة في هذا الدليل. "
                "يغطي هذا المشروع حالياً 6 خدمات رئيسية مرتبطة بحقوق الأشخاص ذوي الإعاقة في الأردن فقط "
                "(البطاقة التعريفية، التأمين الصحي المدني، إعفاء المركبات، إعفاء استقدام عاملات المنازل، "
                "شكاوى العمل/لجنة تكافؤ الفرص ونظام التشغيل، ومركز التأهيل المهني في الرصيفة) "
                "ولا يغطي كامل سجل الخدمات الوطني."
            )
            fees = "غير متوفر ضمن نطاق المصادر الحالية."
            referral = (
                "للخدمات الحكومية العامة في الأردن يرجى زيارة بوابة سند (https://www.sanad.gov.jo) "
                "أو الاتصال بمركز الاتصال الوطني على الرقم 065008080. ولخدمات ذوي الإعاقة يرجى زيارة "
                "https://hcd.gov.jo أو الاتصال على +962 6 5507373."
            )
        else:
            summary = (
                "The curated official sources in this guide do not cover this question. "
                "This project currently covers 6 related disability public services in Jordan "
                "(Disability Identification Card, Civil Health Insurance, Vehicle Customs Exemption, "
                "Domestic Worker Recruitment Exemption, Equal Opportunities Workplace Complaints & "
                "Employment Rights, and the Russeifa VTC Vocational Center) and does not cover Jordan's "
                "entire National Service Register."
            )
            fees = "Not covered in this guide's curated official sources."
            referral = (
                "For general Jordanian government services, check Sanad (https://www.sanad.gov.jo) or "
                "call the National Contact Center at 065008080. For disability services, visit "
                "https://hcd.gov.jo or call HCD at +962 6 5507373."
            )

        return ServiceGuideResponse(
            language=language,
            answered_from_sources=False,
            matched_services=[],
            summary_answer=summary,
            eligibility_overview=[],
            application_steps=[],
            required_documents=[],
            where_and_how_to_apply=[],
            fees_and_timeline=fees,
            caveats=[],
            conflict_notices=[],
            official_agency_referral=referral,
            citations=[],
            privacy_warning=privacy_warning,
            disclaimer=get_information_only_disclaimer(language),
            generation_mode=self.mode_name,
            model_used=self.model_label,
            top_relevance_score=top_score,
        )

    def answer(
        self,
        question: str,
        preferred_language: Literal["auto", "ar", "en"] = "auto",
        service_filter: str | None = None,
        top_k: int | None = None,
    ) -> ServiceGuideResponse:
        safety = check_and_sanitize_query(question)
        language: Literal["ar", "en"] = (
            safety.language if preferred_language == "auto" else preferred_language
        )

        retrieved_hits = self.rag.retrieve(
            safety.sanitized_query,
            k=top_k or self.settings.rag_top_k,
            service_filter=service_filter,
        )
        top_score = retrieved_hits[0][1] if retrieved_hits else 0.0

        # Dual relevance gate:
        # - Queries referencing the disability-services domain pass at min_relevance_score (0.34).
        # - Queries with NO domain anchor require a much higher semantic threshold (0.78) so
        #   unrelated Jordan e-government queries (passports, traffic fines, driving licenses)
        #   abstain honestly instead of falsely matching shared legal/portal vocabulary.
        effective_threshold = (
            self.settings.min_relevance_score
            if (safety.has_domain_anchor or service_filter)
            else max(0.78, self.settings.min_relevance_score)
        )
        if not retrieved_hits or top_score < effective_threshold:
            return self._build_out_of_scope_response(language, safety.privacy_warning, top_score)

        retrieved_docs = [doc for doc, _ in retrieved_hits]
        # Scope conflict checks to docs matching the primary service OR within 0.08 cosine of top hit
        primary_service = retrieved_docs[0].metadata.get("service_id") if retrieved_docs else None
        conflict_candidate_docs = [
            doc
            for doc, score in retrieved_hits
            if doc.metadata.get("service_id") == primary_service or (top_score - score) <= 0.08
        ]
        conflict_notices = detect_source_conflicts(conflict_candidate_docs, language)

        mode_used = self.mode_name
        parsed: LLMServiceAnswer

        if self.llm is None:
            parsed = synthesize_extractive_answer(safety.sanitized_query, retrieved_hits, language)
        else:
            context_str = format_retrieved_context(retrieved_hits)
            lang_name = "Arabic (العربية الفصحى المبسطة)" if language == "ar" else "English"
            formatted_prompt = self.prompt.format(
                question=safety.sanitized_query,
                context=context_str,
                response_language_name=lang_name,
            )
            raw_output = self.llm.invoke(formatted_prompt)
            try:
                parsed = parse_llm_structured_output(raw_output, self.parser)
            except Exception:
                # Safe fallback: never crash the user interface; label fallback honestly
                parsed = synthesize_extractive_answer(safety.sanitized_query, retrieved_hits, language)
                mode_used = f"{self.mode_name}_extractive_fallback"

        caveats = list(parsed.caveats)
        if safety.personal_eligibility_request:
            note = (
                "هذا التطبيق لا يصدر قرارات أهلية شخصية؛ تُحدد الأهلية الرسمية فقط عبر اللجان المختصة في الجهة الحكومية."
                if language == "ar"
                else "This guide cannot determine personal eligibility; only the official agency/committee can make a formal decision."
            )
            if note not in caveats:
                caveats.insert(0, note)

        citations = (
            self._build_verified_citations(parsed.cited_doc_ids, retrieved_hits, language)
            if parsed.answered_from_sources
            else []
        )

        return ServiceGuideResponse(
            language=language,
            answered_from_sources=parsed.answered_from_sources,
            matched_services=parsed.matched_services,
            summary_answer=parsed.summary_answer,
            eligibility_overview=parsed.eligibility_overview,
            application_steps=parsed.application_steps,
            required_documents=parsed.required_documents,
            where_and_how_to_apply=parsed.where_and_how_to_apply,
            fees_and_timeline=parsed.fees_and_timeline,
            caveats=caveats,
            conflict_notices=conflict_notices if parsed.answered_from_sources else [],
            official_agency_referral=parsed.official_agency_referral,
            citations=citations,
            privacy_warning=safety.privacy_warning,
            disclaimer=get_information_only_disclaimer(language),
            generation_mode=mode_used,
            model_used=self.model_label,
            top_relevance_score=top_score,
        )
