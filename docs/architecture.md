# System Architecture & Course-Method Alignment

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

    Prompt --> LLM["5. LLM Backend (src/llm_backends.py)<br/>CourseHuggingFaceLLM (4-bit BnB) / OpenAI-Compatible / Extractive Demo"]
    LLM --> Parse["Pydantic Validation & Verified Citation Binding<br/>(Manifest URL + Date Grounding)"]
    Conflict --> Parse
    Parse --> Response["Validated ServiceGuideResponse JSON + Bilingual UI Cards"]
```

## 2. How Each Component Maps to the Supplied Course Notebooks

| Course Notebook | Taught Technique | How Used or Upgraded in This Project | Why |
|---|---|---|---|
| `Lecture_3_RAG.ipynb` & `update-rag.ipynb` | `PyPDFLoader`, `CharacterTextSplitter`, `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`), `FAISS` | Keeps `HuggingFaceEmbeddings` + `FAISS` + optional `PyPDFLoader`, upgraded to `RecursiveCharacterTextSplitter` and multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` with normalized cosine similarity gating. | Official Jordanian guidance is bilingual (primarily Arabic PDFs/pages plus English laws/announcements). English-only `all-MiniLM-L6-v2` degrades Arabic retrieval; multilingual MiniLM handles cross-lingual AR/EN retrieval cleanly. |
| `Update_OutputParser (1).ipynb` & `langchaincvparser.ipynb` | `PromptTemplate`, `StructuredOutputParser`, `ResponseSchema`, `extract_json_block` | Keeps `PromptTemplate` and upgrades to LangChain **`PydanticOutputParser`** (`LLMServiceAnswer` & `ServiceGuideResponse`) with balanced-brace JSON recovery and manifest-verified `SourceCitation` binding. | Provides strict type validation, nested citation/conflict models, list normalization, and protection against fabricated `.gov.jo` URLs. |
| `Update_Chaining.ipynb` | `CustomHFLLM(LLM)` (`langchain_core.language_models.llms.LLM`) | Implements `CourseHuggingFaceLLM(LLM)` with chat-template formatting and new-token-only decoding (`outputs[0][input_len:]`). | Prevents prompt echo from breaking JSON parsing and keeps clean LangChain `LLM` compatibility. |
| `Quantization.ipynb` | `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)` | Built directly into `CourseHuggingFaceLLM` (`HF_USE_4BIT=true`, NF4 double quantization). | Enables running instruction-tuned multilingual models on a local 6 GB GPU (`Qwen/Qwen2.5-3B-Instruct`) or Kaggle 16 GB T4 GPU (`Qwen/Qwen2.5-7B-Instruct` or `mistralai/Mistral-Nemo-Instruct-2407`). |
| `NGROK_Kaggle.ipynb` & `NGROK_Send_Prompt_Local.ipynb` | FastAPI `/generate` + `pyngrok` + Bearer token | Upgraded to `api/main.py` (`/health`, `/services`, `/query`) and `notebooks/kaggle_rag_backend.ipynb` loading `HF_TOKEN`, `NGROK_AUTHTOKEN`, and `API_AUTH_TOKEN` from **Kaggle Secrets** / `.env`, enforcing constant-time `hmac.compare_digest` and rejecting weak keys like `"secret123"`. | Removes hardcoded secrets, avoids compromised tokens, and enforces secure remote demos. |
| `FineTuning_NewKnowledge.ipynb` & `fine-tune-summary (1).ipynb` | LoRA / QLoRA fine-tuning (Unsloth / PEFT) | **Intentionally NOT used** for public-service rules. | Government procedures change (e.g., 2022 vs. 2025 ID card rules, 2026 domestic worker exemption). RAG allows instant source updates, exact citations, and conflict detection without retraining weights or risking memorized stale rules. |

## 3. Distinctive Value-Add Feature: Deterministic Source-Conflict & Freshness Detection

During live verification of Jordanian `.gov.jo` sources (`2026-12-30`), we discovered genuine discrepancies across official pages published by the same ministries:
1. **HCD 2025 vs. 2022 ID Card Instructions**: Official Gazette No. 6017 (`2025-10-30`, effective `2025-11-29`) repealed 2022 Instructions No. 3, expanded medical report issuers, and omitted the 2/3/5 JOD fee article — yet HCD's live FAQ page still displays the older 2/3 JOD fees and older evaluation centers.
2. **Evaluation Centers & Hotlines**: HCD's updated Arabic portal specifies **Institute for Family Health (IFH)** hubs (`0792299911`, `0790600445–7`), superseding earlier Arjan/Al-Rabba centers and phone `065663131` in the Dec 2023 Ministry of Labour bulletin.
3. **2026 Domestic Worker Exemption Cabinet Update**: HCD announced Cabinet approval allowing a recent 2026 medical report via MoSD directorates without waiting for the Disability ID Card, superseding older assumptions.
4. **Vehicle Exemption Card vs. 2025 ID Card**: Jordan Customs' March 2023 service card still requests original certified medical committee reports.

Rather than relying solely on the LLM to notice these conflicts, `src/conflict_checker.py` inspects metadata (`conflict_group`, `status`, `document_date`) on retrieved FAISS chunks and deterministically attaches structured `SourceConflictNotice` alerts to every affected response.

## 4. Safeguards & Data-Quality Engineering

- **Information-Only Scope**: Every response carries an explicit bilingual non-eligibility-decision disclaimer and an agency referral.
- **Zero-PII Guardrail (`src/safety.py`)**: Regex sanitization redacts 10-digit Jordanian National IDs, personal mobile numbers (preserving public official hotlines like `0792299911`), and email addresses before retrieval or generation, and warns the user immediately.
- **Legacy Arabic PDF Encoding Remediation**: Raw text extraction from the 2023 Civil Health Insurance Gazette PDF produced corrupted mojibake due to legacy font tables. All 3 Gazette pages (`3372–3374`) were visually inspected and curated into clean, verified UTF-8 Markdown (`data/corpus/08_moh_civil_health_insurance_2023.md`).
