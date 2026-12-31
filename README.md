 # 🚀 [Tips Hindawi](https://www.tipshindawi.com/) Challenge (November-January) 2026

> 🏆 This repository is my official submission for the [ **Tips Hindawi** ](https://www.tipshindawi.com/) **Challenge (November-January) 2026**.

## 👤 Participant

| Field            | Value                                          |
| ---------------- | ---------------------------------------------- |
| Full Name        | Osama Idries                                   |
| Project Name     | Jordan Disability Public Services              |
| GitHub Username  | [@Osamaidries](https://github.com/Osamaidries) |
| Challenge Batch  | November-January                               |
| Training Program | Large Language Models (LLMs) Program           |
| Organization     | [**Edrak for Ai**](https://edrak4ai.com/en)    |

---

# 📖 Project Overview

**Jordan Disability Public Services Guide** is an information-only, bilingual (**Arabic RTL & English LTR**) Retrieval-Augmented Generation (RAG) assistant that helps persons with disabilities and their families in Jordan find, compare, and understand **six less familiar official public services and statutory rights** scattered across multiple government agencies.

---

# ✨ Features

* **Bilingual (Arabic & English) Evidence-Grounded RAG:** Uses `HuggingFaceEmbeddings` (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) and `FAISS` with normalized cosine similarity over 121 curated official chunks (`12` verified `.gov.jo` sources) to answer questions in the user's language.
* **Strict Structured Output with LangChain `PydanticOutputParser`:** Upgrades the course's `StructuredOutputParser` to Pydantic v2 (`LLMServiceAnswer` & `ServiceGuideResponse`), returning structured fields for direct answer, eligibility overview, ordered steps, required documents, application locations/hotlines, fees/timeline, caveats, official agency referral, and manifest-verified citations (preventing fabricated `.gov.jo` URLs).
* **Distinctive Value-Add — Deterministic Source-Conflict & Freshness Detector (`src/conflict_checker.py`):** Automatically detects when retrieved official sources contain real-world updates or discrepancies — such as the **2025 ID Card Instructions repealing 2022 Instructions & omitting the 2/3/5 JOD fee article**, **IFH evaluation centers/hotlines superseding older 2023 addresses/phones**, and the **2026 Cabinet decision accepting recent medical reports for domestic worker exemptions without waiting for the ID card** — and surfaces prominent alert banners with source IDs.
* **Privacy & Sensitive-Domain Guardrails (`src/safety.py`):** Automatically detects and redacts accidental 10-digit Jordanian National IDs, personal phone numbers (while preserving public hotlines like `0792299911`), and emails before retrieval or LLM inference, displays a persistent information-only disclaimer, and refuses personal eligibility decisions.
* **Honest Out-of-Scope Abstention:** Dual relevance gating prevents hallucinating answers for uncovered Jordan e-government queries (e.g., passport renewal, traffic fines, driver's licenses) and directs users to [Sanad](https://www.sanad.gov.jo) (`065008080`) or [HCD](https://hcd.gov.jo).
* **Accessible Bilingual Streamlit UI + Secure FastAPI Backend + Kaggle GPU Notebook:** Includes one-click English LTR / Arabic RTL switching, WCAG high-contrast cards, zero-hardcoded-secret Bearer token verification (`hmac.compare_digest`), optional 4-bit BitsAndBytes quantization (`Quantization.ipynb`), and a transparent zero-GPU `extractive_demo` mode for instant CPU verification.

---

# 🛠️ Technologies Used

| **LLM & Quantization** | HuggingFace `transformers`, `torch` (CUDA), `accelerate`, `bitsandbytes` (4-bit NF4 `BitsAndBytesConfig`), `Qwen/Qwen2.5-3B-Instruct` (verified on local RTX 3060 6 GB) / `Qwen/Qwen2.5-7B-Instruct` or `mistralai/Mistral-Nemo-Instruct-2407` (Kaggle T4 16 GB) | Directly follows `Quantization.ipynb` and `Update_Chaining.ipynb` (`CustomHFLLM(LLM)` -> `CourseHuggingFaceLLM`). Fine-tuning (`FineTuning_NewKnowledge.ipynb`) was intentionally avoided because evolving government rules are safer to update via RAG + citations than baked into weights. |
| **RAG & Embeddings** | `langchain`, `langchain-core`, `langchain-community`, `langchain-huggingface`, `langchain-text-splitters`, `faiss-cpu`, `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`), `pypdf` | Directly builds on `Lecture_3_RAG.ipynb` and `update-rag.ipynb`, upgrading English-only `all-MiniLM-L6-v2` to multilingual MiniLM for Arabic + English retrieval. |
| **Structured Output** | LangChain `PromptTemplate` + `PydanticOutputParser` + Pydantic v2 (`BaseModel`) | Investigates and implements `PydanticOutputParser` as an advanced type-safe evolution of `StructuredOutputParser` from `Update_OutputParser (1).ipynb`. |
| **Backend & UI** | `fastapi`, `uvicorn`, `streamlit`, `python-dotenv`, `requests`, optional `pyngrok` (Kaggle only) | Adapts `NGROK_Kaggle.ipynb` while replacing hardcoded tokens (`secret123`) with environment/Kaggle Secrets + constant-time Bearer token auth. |
| **Testing & Verification** | `pytest`, `httpx`, custom live URL checker (`scripts/verify_sources.py`), bilingual evaluation runner (`scripts/run_evaluation.py`) | Verifies retrieval Recall@1/3/5, out-of-scope abstention, PII redaction, API auth, and live GPU `PydanticOutputParser` compliance. |

---

# ⚙️ Installation

### Prerequisites

- **Python 3.11+** (if `python`/`py` is not installed on Windows, install [`uv`](https://docs.astral.sh/uv/) via `winget install --id astral-sh.uv -e` and let `uv` provision Python 3.11 automatically)
- **Optional GPU:** NVIDIA CUDA GPU (tested locally on **NVIDIA GeForce RTX 3060 Laptop 6 GB** with PyTorch `cu124` + 4-bit BitsAndBytes) **or** a free **Kaggle T4 GPU** notebook (`notebooks/kaggle_rag_backend.ipynb`) **or** CPU-only `extractive_demo` mode.

### 1. Create Environment & Install Dependencies (Windows PowerShell)

```powershell
cd C:\Users\osama\.gemini\antigravity\scratch\jordan-disability-services-guide

# Option A: Using uv (recommended when system Python is absent)
uv python install 3.11
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1

# Install CUDA PyTorch (skip the --index-url line for CPU-only setups)
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
# Optional on CUDA GPUs for 4-bit quantization:
uv pip install bitsandbytes
```

### 2. Configure Safe Environment Variables (No Hardcoded Secrets)

```powershell
Copy-Item .env.example .env
# Generate a strong random API token if running the FastAPI backend:
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Edit `.env` locally to set `LLM_BACKEND` (`huggingface_local` or `extractive_demo`) and paste your generated `API_AUTH_TOKEN`. **Never commit `.env` or place any Ngrok/HF tokens in source files or notebooks.** If you previously used an Ngrok token in an earlier Kaggle notebook cell, revoke it in your Ngrok dashboard and generate a fresh one stored exclusively in **Kaggle Secrets**.

### 3. Build the FAISS Vector Index & Verify Official Sources

```powershell
python scripts/build_index.py
python scripts/verify_sources.py
```

---

# 🚀 Usage

### Option 1 — Run the Bilingual Streamlit App Locally (Recommended)

```powershell
# Local GPU LLM mode (uses Qwen/Qwen2.5-3B-Instruct 4-bit by default):
$env:LLM_BACKEND = "huggingface_local"
streamlit run app/streamlit_app.py

# OR instant zero-GPU CPU demo mode (FAISS retrieval + conflict alerts + citations):
$env:LLM_BACKEND = "extractive_demo"
streamlit run app/streamlit_app.py
```

Open `http://127.0.0.1:8501` in your browser, toggle between **English** and **العربية** in the sidebar, and try any public/synthetic sample question or type your own (without entering any personal IDs or medical records).

### Option 2 — Run FastAPI Backend + Streamlit `remote_api` Mode

```powershell
# Terminal 1: Start FastAPI backend (requires strong API_AUTH_TOKEN in .env)
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Start Streamlit and select "remote_api" in the sidebar
streamlit run app/streamlit_app.py
```

### Option 3 — Run Backend on Kaggle GPU (Optional Ngrok Tunnel)

1. Upload this project folder to Kaggle (`/kaggle/working/jordan-disability-services-guide` or attach as a Kaggle Dataset).
2. Enable a **GPU T4 x2 / P100** accelerator.
3. Add `API_AUTH_TOKEN` (and optionally `NGROK_AUTHTOKEN` and `HF_TOKEN`) in **Kaggle Add-ons -> Secrets**.
4. Open and run [notebooks/kaggle_rag_backend.ipynb](notebooks/kaggle_rag_backend.ipynb) cell by cell.
5. Connect your local Streamlit UI in `remote_api` mode using the printed URL and your `API_AUTH_TOKEN`.

### Option 4 — Run Automated Tests & Evaluation

```powershell
# Run full unit & API security test suite (13 tests)
pytest -v tests/test_pipeline.py

# Run 14-question bilingual retrieval benchmark (CPU-fast)
python scripts/run_evaluation.py

# Run retrieval benchmark + live GPU HuggingFace LLM + PydanticOutputParser benchmark
python scripts/run_evaluation.py --run-llm --llm-limit 6
```

---

# 📸 Demo

Both screenshots below were captured directly from the live Streamlit application running locally on `http://127.0.0.1:8501` with `Qwen/Qwen2.5-3B-Instruct` (4-bit BitsAndBytes on RTX 3060) and the live multilingual FAISS vector index.

### 1. English LTR View — Disability Identification Card Query + 2025/2026 Conflict Detection

![English Streamlit Demo — Disability ID Card & Conflict Alerts](assets/demo_en_id_card.png)

### 2. Arabic RTL View — 2026 Domestic Worker Exemption Cabinet Update

![Arabic RTL Streamlit Demo — 2026 Domestic Worker Exemption Update](assets/demo_ar_domestic_worker.png)

### Built-In Public / Synthetic Demo Questions (No Personal Data)

| Topic | Example Question (EN / AR) | What It Demonstrates |
|---|---|---|
| Disability ID Card | *"How do I apply for Jordan's Disability Identification Card, what documents are required, and where are the evaluation centers now?"* | Multi-step structured output + 2025 vs. 2022 Instructions & IFH center conflict alert |
| Domestic Worker Exemption | *"هل يشترط إصدار البطاقة التعريفية للحصول على إعفاء استقدام عاملة منزل لذوي الإعاقة أم يكفي تقرير طبي؟"* | Surfaces the 2026 Cabinet update accepting recent 2026 medical reports via MoSD directorates |
| Civil Health Insurance | *"كم رسوم بطاقة التأمين الصحي المدني للأشخاص ذوي الإعاقة، وما هي قواعد أجور المرافق؟"* | Cleanly transcribed 2023 Gazette rules (1 JOD issue/renewal, 3 JOD replacement, companion rules) |
| Vehicle Customs Exemption | *"What are the steps, engine size limits, and 12,000 JOD ceiling for a disability vehicle customs exemption?"* | Cross-document synthesis across Customs Card `QPS-120-03-01` & Bylaw No. 50/2020 |
| Workplace Complaints | *"How can a worker with a disability file a workplace discrimination complaint in Jordan?"* | Equal Opportunities Committee channels + 4% / 1-worker hiring quotas (Bylaw No. 35/2021) |
| Out-of-Scope Honesty Test | *"How do I renew my Jordanian passport and pay municipal property tax online?"* | Honest abstention (`answered_from_sources: false`, 0 fabricated citations, Sanad referral) |

---

# 📈 Results

| Verification Check | Measured Result | Notes |
|---|---|---|
| **Live Official URL Audit** (`scripts/verify_sources.py`) | **12 / 12 (100%)** HTTP 200 | All curated `.gov.jo` URLs verified live on `2026-12-30` |
| **Automated Test Suite** (`pytest -v tests/test_pipeline.py`) | **13 / 13 (100%)** passed | Covers manifest integrity, secret-leak scan, PII redaction, `PydanticOutputParser` + JSON repair, multilingual retrieval, conflict detection, out-of-scope abstention, and FastAPI Bearer token auth |
| **Multilingual FAISS Retrieval** (12 in-scope AR + EN queries across 6 services) | **Recall@1: 100% (12/12)**, **Recall@3: 100%**, **Recall@5: 100%** | `paraphrase-multilingual-MiniLM-L12-v2` over 121 chunks (`data/index/`) |
| **Out-of-Scope Abstention** (EN passport/tax + AR driver's license/traffic fines) | **100% (2/2)** honest abstention | Dual domain-anchor + cosine relevance gate prevented false matches to shared licensing/passport vocabulary |
| **Live GPU LLM + `PydanticOutputParser`** (`Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4 on RTX 3060, 6 representative AR/EN/OOS queries) | **100% (6/6)** strict Pydantic JSON parse rate | Avg latency **44.36s** on 6 GB laptop GPU (OOS abstention in `0.01s`); every in-scope answer grounded to verified `.gov.jo` citations |
| **Live Browser UI Verification** (`http://127.0.0.1:8501`) | **Pass (EN LTR + AR RTL)** | Verified zero Python/Streamlit errors, high-contrast dark-mode readability after visual inspection, and all 6 services + 12 sources rendered in the Sources tab |

---

# 🔮 Future Improvements

* **Higher-Capacity Arabic-Strong Models on Kaggle/Cloud GPU:** Benchmark `Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-Nemo-Instruct-2407`, or Arabic-specialized 7B–9B models on Kaggle T4/L4 GPUs to eliminate mixed-language phrasing and further improve factual completeness.
* **Automated Source-Change Monitoring & Arabic OCR Pipeline:** Schedule periodic checks on `.gov.jo` endpoints to detect new Official Gazette updates and add an Arabic OCR/vision extraction pipeline for legacy-encoded Gazette PDFs (like the 2023 Civil Health Insurance PDF).
* **Targeted Expansion Within Disability & Social-Protection Services:** Add verified official Ministry of Higher Education (MoHESR) university-admission/tuition-exemption instructions, official Ministry of Social Development (MoSD) domestic-worker financial-threshold checklists, and Sanad digital-ID station guides once fetched directly from official `.gov.jo` documents.
* **Voice & Screen-Reader Accessibility Enhancements:** Add Arabic/English text-to-speech playback and keyboard-first navigation testing to make the guide even more accessible to blind and low-vision users.

---

# 📚 About the Challenge

This project was developed as part of the [**Tips Hindawi**](https://www.tipshindawi.com/) **Challenge (November-January) 2026**.

[Tips Hindawi](https://www.tipshindawi.com/) is the internships department of [**Edrak for Ai**](https://edrak4ai.com/en), and the challenge encourages participants to build real-world projects, apply practical skills, and showcase their work through GitHub.

For more information about the challenge, training programs, and upcoming batches, visit the official [Tips Hindawi](https://www.tipshindawi.com/) website.

---

# 📄 License

This project is shared for educational and portfolio purposes.
