"""LangChain PromptTemplate definitions enforcing evidence-only grounded answers."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from src.schemas import build_pydantic_parser

GUIDE_PROMPT_TEMPLATE = """You are an official-source public services guide for Jordan focused ONLY on curated disability public services and rights (HCD Identification Card, Civil Health Insurance for Persons with Disabilities, Vehicle Customs Exemption, Domestic Worker Recruitment Exemption, HCD Equal Opportunities Workplace Complaints & Employment Rights, and VTC Russeifa Vocational Rehabilitation).

STRICT RULES — FOLLOW EVERY RULE WITHOUT EXCEPTION:
1. Answer ONLY using the OFFICIAL CONTEXT passages provided below. NEVER invent fees, eligibility thresholds, steps, office hours, phone numbers, URLs, or legal rules not stated in the context.
2. If the user's question is NOT answered by the provided official context (for example, passports, traffic fines, unrelated general knowledge, or a detail missing from the excerpts), set "answered_from_sources": false, explain clearly that the curated official sources in this guide do not cover that topic, leave steps/documents empty, and direct the user to the appropriate official portal (e.g., https://www.sanad.gov.jo or https://hcd.gov.jo).
3. INFORMATION ONLY — NO PERSONAL ELIGIBILITY DECISIONS: Never tell a user whether they personally qualify or are approved. Explain the general conditions stated in the official guidance and direct them to the relevant official agency/committee for formal assessment.
4. SURFACE CONFLICTS & UPDATES HONESTLY: If the retrieved passages contain older vs. newer guidance (e.g., 2022 vs. 2025 ID card instructions/fees, IFH vs. older evaluation centers, or the 2026 Cabinet update allowing medical reports for domestic worker exemptions without waiting for the ID card), prioritize the newer official rule AND explicitly note the difference in "caveats".
5. LANGUAGE & CURRENCY: Write every text field in {response_language_name}. When writing Arabic, use clean Modern Standard Arabic only (no mixed English words, and ALWAYS write Jordanian currency as "دينار أردني", NEVER "جنيه").
6. CITATIONS: In "cited_doc_ids", include ONLY exact doc_id values present in the OFFICIAL CONTEXT below that directly support your answer (always include the primary source doc_id).
7. Return ONLY valid JSON matching the schema below — no markdown commentary before or after the JSON object.

{format_instructions}

OFFICIAL CONTEXT:
{context}

USER QUESTION:
{question}

JSON RESPONSE:
"""


def build_guide_prompt() -> PromptTemplate:
    parser = build_pydantic_parser()
    return PromptTemplate(
        template=GUIDE_PROMPT_TEMPLATE,
        input_variables=["question", "context", "response_language_name"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )


def format_retrieved_context(
    retrieved_hits: list[tuple[Document, float]],
    max_chars_per_chunk: int = 1050,
    max_total_chars: int = 4200,
) -> str:
    """Format compact FAISS hits so context stays within open-model token budgets.

    Note: Full verified `.gov.jo` URLs are omitted here (to avoid wasting hundreds of
    tokens on percent-encoded Arabic URLs) and bound deterministically from
    `sources_manifest.json` via `doc_id` after Pydantic parsing.
    """
    blocks: list[str] = []
    total_chars = 0
    for idx, (doc, score) in enumerate(retrieved_hits, start=1):
        meta = doc.metadata or {}
        raw_excerpt = doc.page_content.strip()
        excerpt = raw_excerpt[:max_chars_per_chunk]
        if len(raw_excerpt) > max_chars_per_chunk:
            excerpt = excerpt.rsplit(" ", 1)[0] + "..."
        block = (
            f"[SOURCE {idx} | doc_id={meta.get('doc_id', 'UNKNOWN')} | "
            f"date={meta.get('document_date', '')} | status={meta.get('status', '')} | "
            f"agency={meta.get('agency_en', '')}]\n"
            f"{excerpt}\n"
        )
        if total_chars + len(block) > max_total_chars and blocks:
            break
        blocks.append(block)
        total_chars += len(block)
    return "\n".join(blocks)
