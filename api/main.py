"""FastAPI backend serving the Jordan Disability Public Services RAG Guide.

Upgrades the course `NGROK_Kaggle.ipynb` FastAPI pattern by replacing hardcoded
demo credentials (`secret123`) with environment-variable Bearer token checks
using constant-time comparison (`hmac.compare_digest`) and returning Pydantic-
validated `ServiceGuideResponse` payloads.
"""

from __future__ import annotations

import hmac
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.schemas import ServiceGuideResponse
from src.service_guide import JordanServiceGuide

WEAK_PLACEHOLDER_TOKENS = {
    "",
    "secret123",
    "replace-with-a-random-32-byte-secret",
    "changeme",
    "password",
    "token",
}

app = FastAPI(
    title="Jordan Public Services Guide API (Disability Rights & Support)",
    description=(
        "Information-only multilingual RAG API grounded in curated official Jordanian "
        "government sources (HCD, Ministry of Labour, Jordan Customs, Ministry of Health)."
    ),
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="User question in Arabic or English.")
    language: Literal["auto", "ar", "en"] = Field(default="auto")
    service_filter: str | None = Field(default=None, description="Optional service_id filter.")
    top_k: int = Field(default=5, ge=1, le=8)


@lru_cache(maxsize=1)
def get_guide() -> JordanServiceGuide:
    return JordanServiceGuide(get_settings())


def verify_bearer_token(authorization: str | None = Header(default=None)) -> None:
    """Validate Authorization: Bearer <API_AUTH_TOKEN> when configured."""
    expected = get_settings().api_auth_token
    if expected.lower() in WEAK_PLACEHOLDER_TOKENS:
        raise HTTPException(
            status_code=503,
            detail=(
                "Server API_AUTH_TOKEN is not configured securely. Set a strong random "
                "API_AUTH_TOKEN in the environment or Kaggle Secrets before starting the API."
            ),
        )
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer authorization token.")
    provided = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid Bearer token.")


@app.get("/health")
def health() -> dict[str, object]:
    cfg = get_settings()
    guide = get_guide()
    return {
        "status": "ok",
        "backend_mode": guide.mode_name,
        "model": guide.model_label,
        "embedding_model": cfg.embedding_model_id,
        "services_count": len(guide.list_services()),
        "sources_count": len(guide.list_sources()),
    }


@app.get("/services")
def services() -> dict[str, object]:
    guide = get_guide()
    return {
        "services": guide.list_services(),
        "sources": guide.list_sources(),
    }


@app.post("/query", response_model=ServiceGuideResponse)
def query_service_guide(
    payload: QueryRequest,
    _: None = Depends(verify_bearer_token),
) -> ServiceGuideResponse:
    guide = get_guide()
    return guide.answer(
        question=payload.question,
        preferred_language=payload.language,
        service_filter=payload.service_filter,
        top_k=payload.top_k,
    )
