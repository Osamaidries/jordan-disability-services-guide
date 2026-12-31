# System Architecture & Design Decisions

## 1. High-Level Architecture

```mermaid
flowchart TD
    User["User (Arabic RTL or English LTR)"] --> UI["Streamlit Bilingual UI (app/streamlit_app.py)"]
    UI -->|Direct Python call OR Bearer-auth HTTP| API["FastAPI Backend (api/main.py)"]
    UI --> Guide["JordanServiceGuide Orchestrator (src/service_guide.py)"]
    API --> Guide

    Guide --> Safety["1. Privacy & PII Guardrail (src/safety.py)<br/>Redacts National IDs, Phones, Emails; Detects AR/EN"]
    Safety --> RAG["2. Multilingual FAISS Retriever (src/rag_pipeline.py)<br/>paraphrase-multilingual-MiniLM-L12-v2 + Cosine Gate"]
    Corpus["Curated Official Corpus (12 .gov.jo Docs, 6 Services)<br/>+ sources_manifest.json"] --> RAG

    RAG -->|top_sim < threshold| Abstain["Honest Out-of-Scope Abstention<br/>Directs user to Sanad / HCD"]
    RAG -->|in-scope chunks| Conflict["3. Source Conflict & Freshness Detector (src/conflict_checker.py)<br/>Flags 2022 vs 2025 ID Card & 2026 Domestic Worker Updates"]
    RAG -->|formatted evidence| Prompt["4. LangChain PromptTemplate + PydanticOutputParser<br/>(src/prompts.py, src/schemas.py)"]

    Prompt --> LLM["5. LLM Backend (src/llm_backends.py)<br/>LocalHuggingFaceLLM (4-bit BnB) / OpenAI-Compatible / Extractive Demo"]
    LLM --> Parse["Pydantic Validation & Verified Citation Binding<br/>(Manifest URL + Date Grounding)"]
    Conflict --> Parse
    Parse --> Response["Validated ServiceGuideResponse JSON + Bilingual UI Cards"]
```

## 2. Core Component Design & Trade-Offs

| Component | Implementation | Why This Choice |
|---|---|---|
| **Multilingual Retrieval (`src/rag_pipeline.py`)** | `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings` (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`), `FAISS`, normalized cosine similarity + dual domain relevance gate | Official Jordanian guidance spans Arabic legislation/bulletins and English laws/announcements. Multilingual MiniLM handles cross-lingual AR/EN retrieval cleanly, while the dual relevance gate prevents false matches on unrelated e-government topics (passports, traffic fines, driving licenses). |
| **Structured Output (`src/schemas.py`, `src/prompts.py`)** | LangChain `PromptTemplate` + `PydanticOutputParser` (`LLMServiceAnswer` & `ServiceGuideResponse`) with balanced-brace JSON recovery and manifest-verified `SourceCitation` binding | Enforces strict Pydantic v2 types and nested citation/conflict schemas, tolerates minor open-model formatting quirks, and binds `.gov.jo` URLs deterministically from `sources_manifest.json` so URLs cannot be fabricated. |
| **LLM Inference & Quantization (`src/llm_backends.py`)** | `LocalHuggingFaceLLM(LLM)` with chat-template formatting, new-token-only decoding, and optional 4-bit NF4 `BitsAndBytesConfig` quantization | Fits instruction-tuned multilingual models onto consumer 6 GB GPUs (`Qwen/Qwen2.5-3B-Instruct`) or Kaggle 16 GB T4 GPUs (`Qwen/Qwen2.5-7B-Instruct` / `mistralai/Mistral-Nemo-Instruct-2407`) without prompt echo breaking JSON parsing. |
| **RAG vs. Fine-Tuning** | Retrieval-Augmented Generation over curated Markdown + manifest metadata (no weight fine-tuning) | Government procedures and exemptions change frequently (e.g., 2022 vs. 2025 ID card instructions, 2026 domestic worker Cabinet update). RAG supports immediate source updates, exact citations, and explicit conflict detection without memorizing stale rules. |
| **API & Deployment (`api/main.py`, `notebooks/kaggle_rag_backend.ipynb`)** | FastAPI (`/health`, `/services`, `/query`) secured by environment / Kaggle Secrets `API_AUTH_TOKEN` checked via `hmac.compare_digest` + optional `pyngrok` tunnel | Keeps all credentials out of source code and notebooks, rejects weak placeholder tokens, and supports both local GPU/CPU execution and remote Kaggle GPU hosting. |

## 3. Distinctive Value-Add Feature: Deterministic Source-Conflict & Freshness Detection

During live verification of Jordanian `.gov.jo` sources (`2026-12-30`), several real-world discrepancies were identified across official agency pages:
1. **HCD 2025 vs. 2022 ID Card Instructions**: Official Gazette No. 6017 (`2025-10-30`, effective `2025-11-29`) repealed 2022 Instructions No. 3, expanded accepted medical report issuers, and omitted the 2/3/5 JOD fee article — yet HCD's live FAQ page still displays the older 2/3 JOD fees and older evaluation centers.
2. **Evaluation Centers & Hotlines**: HCD's updated Arabic portal specifies **Institute for Family Health (IFH)** hubs (`0792299911`, `0790600445–7`), superseding earlier Arjan/Al-Rabba centers and phone `065663131` in the Dec 2023 Ministry of Labour bulletin.
3. **2026 Domestic Worker Exemption Cabinet Update**: HCD announced Cabinet approval allowing a recent 2026 medical report via MoSD directorates without waiting for the Disability ID Card, superseding older assumptions.
4. **Vehicle Exemption Card vs. 2025 ID Card**: Jordan Customs' March 2023 service card still requests original certified medical committee reports.

Rather than relying solely on the LLM to notice these conflicts, `src/conflict_checker.py` inspects metadata (`conflict_group`, `status`, `document_date`) on retrieved FAISS chunks and deterministically attaches structured `SourceConflictNotice` alerts to every affected response.

## 4. Safeguards & Data-Quality Engineering

- **Information-Only Scope**: Every response carries an explicit bilingual non-eligibility-decision disclaimer and an agency referral.
- **Zero-PII Guardrail (`src/safety.py`)**: Regex sanitization redacts 10-digit Jordanian National IDs, personal mobile numbers (preserving public official hotlines like `0792299911`), and email addresses before retrieval or generation, and warns the user immediately.
- **Legacy Arabic PDF Encoding Remediation**: Raw text extraction from the 2023 Civil Health Insurance Gazette PDF produced corrupted mojibake due to legacy font tables. All 3 Gazette pages (`3372–3374`) were visually inspected and curated into clean, verified UTF-8 Markdown (`data/corpus/08_moh_civil_health_insurance_2023.md`).
