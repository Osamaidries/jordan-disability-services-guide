"""Automated test suite for Jordan Disability Public Services Guide."""

from __future__ import annotations

import json
import os
import re
import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.config import PROJECT_ROOT, get_settings
from src.conflict_checker import detect_source_conflicts
from src.rag_pipeline import MultilingualRAGStore, load_manifest
from src.safety import check_and_sanitize_query, detect_language
from src.schemas import (
    LLMServiceAnswer,
    ServiceGuideResponse,
    build_pydantic_parser,
    parse_llm_structured_output,
)
from src.service_guide import JordanServiceGuide


@pytest.fixture(scope="module")
def rag_store() -> MultilingualRAGStore:
    store = MultilingualRAGStore(get_settings())
    store.load_or_build()
    return store


@pytest.fixture(scope="module")
def extractive_guide(rag_store: MultilingualRAGStore) -> JordanServiceGuide:
    return JordanServiceGuide(rag_store=rag_store, backend_override="extractive_demo")


def test_manifest_and_corpus_integrity() -> None:
    manifest = load_manifest()
    assert len(manifest["services"]) == 6
    assert len(manifest["documents"]) == 12
    for doc in manifest["documents"]:
        path = PROJECT_ROOT / "data" / "corpus" / doc["filename"]
        assert path.exists(), f"Missing corpus file: {path}"
        assert path.stat().st_size > 500
        assert doc["source_url"].startswith("https://")
        assert ".gov.jo" in doc["source_url"]
        assert doc["checked_date"] == "2026-12-30"


def test_no_hardcoded_secrets_or_cv_data_in_repo() -> None:
    forbidden_patterns = [
        r"secret123",
        r"hf_[A-Za-z0-9]{20,}",
        r"[0-9][A-Za-z0-9]{20,}_[A-Za-z0-9]{15,}",  # ngrok token shape
    ]
    checked_extensions = {".py", ".md", ".json", ".ipynb", ".example"}
    for path in PROJECT_ROOT.rglob("*"):
        if ".venv" in path.parts or "data" in path.parts and path.suffix == ".faiss":
            continue
        if path.is_file() and path.suffix in checked_extensions:
            if path.name == "test_pipeline.py" or path.name == "main.py":
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pat in forbidden_patterns:
                if pat == r"secret123" and path.suffix in {".md", ".ipynb", ".example"}:
                    # Allowed only when explicitly warning against weak keys in docs/comments
                    continue
                assert not re.search(pat, text), f"Forbidden secret pattern {pat} found in {path}"


def test_language_detection_and_pii_redaction() -> None:
    assert detect_language("كيف أتقدم للبطاقة التعريفية؟") == "ar"
    assert detect_language("How do I apply for Civil Health Insurance?") == "en"

    res_pii = check_and_sanitize_query(
        "My national ID is 9981023456, phone 0791234567, email user@example.com. Do I qualify?"
    )
    assert res_pii.pii_detected is True
    assert "[REDACTED_ID]" in res_pii.sanitized_query
    assert "[REDACTED_PHONE]" in res_pii.sanitized_query
    assert "[REDACTED_EMAIL]" in res_pii.sanitized_query
    assert res_pii.personal_eligibility_request is True
    assert res_pii.privacy_warning is not None

    # Public official IFH hotline must NOT be redacted
    res_official = check_and_sanitize_query("Is 0792299911 the official HCD/IFH hotline?")
    assert res_official.pii_detected is False
    assert "0792299911" in res_official.sanitized_query


def test_pydantic_output_parser_valid_and_repair() -> None:
    parser = build_pydantic_parser()
    valid_json = """```json
    {
      "answered_from_sources": true,
      "matched_services": ["Disability Identification Card"],
      "summary_answer": "Apply online through HCD e-services and attend an IFH multidisciplinary evaluation.",
      "eligibility_overview": ["Jordanian national with a permanent disability (24+ months)."],
      "application_steps": ["Submit online application with initial medical report."],
      "required_documents": ["Initial medical report signed by a specialist."],
      "where_and_how_to_apply": ["IFH Sweileh, Irbid, and Karak centers."],
      "fees_and_timeline": "2025 instructions omit the 2022 fee schedule; verify with HCD/IFH.",
      "caveats": ["Not an official eligibility decision."],
      "official_agency_referral": "Contact HCD at +962 6 5507373.",
      "cited_doc_ids": ["HCD-2025-INSTRUCTIONS"]
    }
    ```"""
    parsed = parse_llm_structured_output(valid_json, parser)
    assert isinstance(parsed, LLMServiceAnswer)
    assert parsed.answered_from_sources is True
    assert parsed.cited_doc_ids == ["HCD-2025-INSTRUCTIONS"]

    # Trailing comma & string-for-list recovery
    messy = """Here is the output:
    {
      "answered_from_sources": true,
      "matched_services": "Civil Health Insurance",
      "summary_answer": "Requires HCD ID Card and no other insurance.",
      "fees_and_timeline": "1 JOD issuance/renewal",
      "official_agency_referral": "Ministry of Health",
      "cited_doc_ids": ["MOH-HEALTH-INSURANCE-2023",],
    }"""
    repaired = parse_llm_structured_output(messy, parser)
    assert repaired.matched_services == ["Civil Health Insurance"]
    assert repaired.cited_doc_ids == ["MOH-HEALTH-INSURANCE-2023"]


@pytest.mark.parametrize(
    ("query", "expected_service"),
    [
        ("How do I apply for the Disability Identification Card in Jordan?", "disability_id_card"),
        ("ما شروط التأمين الصحي المدني للأشخاص ذوي الإعاقة وكم رسم البطاقة؟", "civil_health_insurance"),
        ("What is the engine size limit and 12000 JOD cap for disability vehicle customs exemption?", "vehicle_customs_exemption"),
        ("هل أحتاج للبطاقة التعريفية لإعفاء استقدام عاملة منزل أم يكفي تقرير طبي؟", "domestic_worker_exemption"),
        ("How to file a workplace disability discrimination complaint with Equal Opportunities Committee?", "workplace_complaints_and_employment"),
        ("ما مزايا مركز التأهيل والتشغيل المهني في الرصيفة والمكافأة الشهرية؟", "vocational_rehabilitation"),
    ],
)
def test_multilingual_retrieval_hits_expected_service(
    rag_store: MultilingualRAGStore,
    query: str,
    expected_service: str,
) -> None:
    hits = rag_store.retrieve(query, k=5)
    assert hits, f"No chunks retrieved for: {query}"
    services_found = [doc.metadata["service_id"] for doc, _ in hits[:3]]
    assert expected_service in services_found, f"Expected {expected_service}, got {services_found}"


def test_conflict_detection_surfaces_real_updates(extractive_guide: JordanServiceGuide) -> None:
    res_dw = extractive_guide.answer(
        "هل يشترط البطاقة التعريفية للحصول على إعفاء استقدام عاملة منزل؟"
    )
    assert res_dw.answered_from_sources is True
    assert any("2026" in n.topic or "2026" in n.summary for n in res_dw.conflict_notices)

    res_id = extractive_guide.answer(
        "Where are the Disability Identification Card diagnostic committees located and what are the fees?"
    )
    assert res_id.answered_from_sources is True
    assert any("2025" in n.topic or "IFH" in n.summary for n in res_id.conflict_notices)


def test_out_of_scope_query_abstains_honestly(extractive_guide: JordanServiceGuide) -> None:
    res = extractive_guide.answer("How do I renew my Jordanian passport and book flights to Aqaba?")
    assert res.answered_from_sources is False
    assert res.citations == []
    assert "sanad.gov.jo" in res.official_agency_referral.lower()


def test_fastapi_endpoints_and_bearer_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    from api import main as api_main

    api_main.get_guide.cache_clear()
    monkeypatch.setenv("LLM_BACKEND", "extractive_demo")

    # Reject weak token configuration
    monkeypatch.setenv("API_AUTH_TOKEN", "secret123")
    client = TestClient(api_main.app)
    r_weak = client.post(
        "/query",
        json={"question": "How do I apply for the HCD ID card?"},
        headers={"Authorization": "Bearer secret123"},
    )
    assert r_weak.status_code == 503

    # Accept strong random token
    strong_token = secrets.token_urlsafe(32)
    monkeypatch.setenv("API_AUTH_TOKEN", strong_token)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["services_count"] == 6

    r_unauth = client.post("/query", json={"question": "How do I apply for the HCD ID card?"})
    assert r_unauth.status_code == 401

    r_ok = client.post(
        "/query",
        json={"question": "What are the Civil Health Insurance fees for persons with disabilities?"},
        headers={"Authorization": f"Bearer {strong_token}"},
    )
    assert r_ok.status_code == 200
    validated = ServiceGuideResponse.model_validate(r_ok.json())
    assert validated.answered_from_sources is True
    assert validated.citations
