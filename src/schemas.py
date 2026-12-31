"""Pydantic v2 structured output schemas & LangChain PydanticOutputParser helpers.

Upgrades the course-taught `StructuredOutputParser` / `ResponseSchema` pattern
to `PydanticOutputParser`, adding type enforcement, nested models, field
constraints, and resilient JSON extraction for open-weights LLMs.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    """Official source citation grounding an answer."""

    doc_id: str = Field(description="Curated source document identifier (e.g., HCD-2025-INSTRUCTIONS).")
    title: str = Field(description="Official document or web page title.")
    agency: str = Field(description="Issuing Jordanian government agency.")
    source_url: str = Field(description="Direct official .gov.jo URL verified in the manifest.")
    document_date: str = Field(description="Publication, Gazette, or official last-updated date.")
    checked_date: str = Field(description="Date this source was verified live (YYYY-MM-DD).")
    status: str = Field(
        default="current",
        description="Freshness status: 'current' or 'partially_superseded'.",
    )
    evidence_excerpt: str = Field(
        default="",
        description="Short grounded passage from the retrieved official source.",
    )


class SourceConflictNotice(BaseModel):
    """Explicit alert surfaced when official sources conflict or reflect policy updates."""

    topic: str = Field(description="Topic where official sources differ or were updated.")
    severity: Literal["high", "medium", "info"] = Field(default="medium")
    summary: str = Field(description="Plain-language explanation of the discrepancy or update.")
    related_doc_ids: list[str] = Field(default_factory=list)


class LLMServiceAnswer(BaseModel):
    """Schema parsed directly from the LLM via LangChain PydanticOutputParser."""

    answered_from_sources: bool = Field(
        description=(
            "True ONLY if the retrieved official context directly answers the user's question; "
            "False if the question is outside the curated Jordan disability services corpus or "
            "the sources do not contain the requested fact."
        )
    )
    matched_services: list[str] = Field(
        default_factory=list,
        description="Names of the official Jordan public service(s) relevant to the question.",
    )
    summary_answer: str = Field(
        description=(
            "Clear, concise, plain-language answer in the same language as the user's question, "
            "strictly grounded in the retrieved context. Never invent fees, rules, or eligibility decisions."
        )
    )
    eligibility_overview: list[str] = Field(
        default_factory=list,
        description="General official conditions stated in the retrieved sources (information only, not a personal decision).",
    )
    application_steps: list[str] = Field(
        default_factory=list,
        description="Ordered official steps explicitly stated in the retrieved sources.",
    )
    required_documents: list[str] = Field(
        default_factory=list,
        description="Documents explicitly listed by official guidance in the retrieved sources.",
    )
    where_and_how_to_apply: list[str] = Field(
        default_factory=list,
        description="Official portals, centers, working hours, or hotlines explicitly stated in the retrieved sources.",
    )
    fees_and_timeline: str = Field(
        default="Not specified in the retrieved official sources.",
        description="Official fees and standard processing time if explicitly stated, otherwise state clearly that it is not specified.",
    )
    caveats: list[str] = Field(
        default_factory=list,
        description="Important caveats, missing details, or differences between older and newer official guidance.",
    )
    official_agency_referral: str = Field(
        description="Which official Jordanian agency/contact the user should reach for authoritative confirmation or case-specific decisions."
    )
    cited_doc_ids: list[str] = Field(
        default_factory=list,
        description="List of exact doc_id values from the retrieved context that support this answer.",
    )


class ServiceGuideResponse(BaseModel):
    """Full validated response returned by the RAG pipeline, FastAPI, and Streamlit UI."""

    language: Literal["ar", "en"]
    answered_from_sources: bool
    matched_services: list[str] = Field(default_factory=list)
    summary_answer: str
    eligibility_overview: list[str] = Field(default_factory=list)
    application_steps: list[str] = Field(default_factory=list)
    required_documents: list[str] = Field(default_factory=list)
    where_and_how_to_apply: list[str] = Field(default_factory=list)
    fees_and_timeline: str
    caveats: list[str] = Field(default_factory=list)
    conflict_notices: list[SourceConflictNotice] = Field(default_factory=list)
    official_agency_referral: str
    citations: list[SourceCitation] = Field(default_factory=list)
    privacy_warning: str | None = None
    disclaimer: str
    generation_mode: str = Field(
        description="Execution backend that generated this response (e.g., huggingface_local, extractive_demo, remote_api)."
    )
    model_used: str = Field(default="")
    top_relevance_score: float = Field(default=0.0)


def build_pydantic_parser() -> PydanticOutputParser[LLMServiceAnswer]:
    """Build LangChain PydanticOutputParser for LLMServiceAnswer."""
    return PydanticOutputParser(pydantic_object=LLMServiceAnswer)


def extract_json_payload(raw_text: str) -> str:
    """Extract the most likely JSON object from raw LLM output.

    Improves on the regex `extract_json_block` helper from the supplied
    Update_OutputParser and langchaincvparser notebooks by handling fenced blocks,
    unfenced JSON, and trailing prose safely.
    """
    text = raw_text.strip()

    # 1. Prefer fenced ```json ... ``` blocks (take the last complete block)
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[-1].strip()

    # 2. Fall back to balanced outer braces scan
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model output.")

    depth = 0
    in_string = False
    escape = False
    last_valid_end = -1
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                last_valid_end = idx
                break

    if last_valid_end != -1:
        return text[start : last_valid_end + 1].strip()

    # 3. Last resort: from first '{' to last '}'
    end = text.rfind("}")
    if end > start:
        return text[start : end + 1].strip()
    raise ValueError("Incomplete JSON object in model output.")


def parse_llm_structured_output(
    raw_text: str,
    parser: PydanticOutputParser[LLMServiceAnswer] | None = None,
) -> LLMServiceAnswer:
    """Parse and validate LLM text into LLMServiceAnswer via PydanticOutputParser."""
    active_parser = parser or build_pydantic_parser()
    candidate = extract_json_payload(raw_text)

    # First attempt: LangChain's PydanticOutputParser directly
    try:
        return active_parser.parse(candidate)
    except Exception:
        pass

    # Second attempt: clean common open-model JSON issues (trailing commas, smart quotes)
    cleaned = candidate.replace("\u201c", '"').replace("\u201d", '"')
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    data = json.loads(cleaned)

    # Normalize list fields if a smaller model emitted a single string instead of a list
    list_fields = (
        "matched_services",
        "eligibility_overview",
        "application_steps",
        "required_documents",
        "where_and_how_to_apply",
        "caveats",
        "cited_doc_ids",
    )
    for field in list_fields:
        val = data.get(field)
        if isinstance(val, str):
            data[field] = [val] if val.strip() else []
        elif val is None:
            data[field] = []

    if not data.get("fees_and_timeline"):
        data["fees_and_timeline"] = "Not specified in the retrieved official sources."
    if not data.get("official_agency_referral"):
        data["official_agency_referral"] = (
            "Please contact the Higher Council for the Rights of Persons with Disabilities (HCD) "
            "at +962 6 5507373 or visit https://hcd.gov.jo for official confirmation."
        )

    return LLMServiceAnswer.model_validate(data)
