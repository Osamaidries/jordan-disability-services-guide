"""Bilingual (Arabic RTL / English LTR) Streamlit UI for Jordan Disability Public Services Guide."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, get_settings
from src.rag_pipeline import MultilingualRAGStore, load_manifest
from src.schemas import ServiceGuideResponse
from src.service_guide import JordanServiceGuide

# ---------------------------------------------------------------------------
# Page Configuration & Accessible Bilingual Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Jordan Disability Public Services Guide | دليل خدمات ذوي الإعاقة",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "title": "Jordan Public Services Guide — Disability Rights & Support",
        "subtitle": (
            "An evidence-grounded Arabic/English RAG guide to 6 less familiar official public services "
            "for persons with disabilities and their families in Jordan."
        ),
        "privacy_banner": (
            "Information Guide Only — Privacy & Safety Notice: Do NOT enter National ID numbers, "
            "phone numbers, or medical records. This app does not store personal information and "
            "does NOT make official eligibility decisions."
        ),
        "tab_ask": "Ask the Guide",
        "tab_sources": "Covered Services & Verified Sources",
        "sidebar_settings": "Settings",
        "ui_language": "Interface Language / لغة الواجهة",
        "backend_label": "Inference Backend",
        "service_filter_label": "Focus on a Specific Service (Optional)",
        "all_services": "All 6 Covered Services",
        "quick_questions": "Try a Public / Synthetic Sample Question",
        "ask_placeholder": "Ask in English or Arabic (e.g., How do I apply for the HCD Disability Identification Card?)",
        "ask_button": "Get Verified Guidance",
        "summary_heading": "Direct Answer",
        "conflict_heading": "Official Policy Updates & Source Discrepancies",
        "steps_heading": "Official Application Steps",
        "docs_heading": "Required Documents",
        "eligibility_heading": "General Eligibility Overview (Info Only)",
        "where_heading": "Where & How to Apply",
        "fees_heading": "Fees & Standard Timeline",
        "caveats_heading": "Important Caveats",
        "referral_heading": "Official Agency Referral",
        "citations_heading": "Verified Official Sources & Evidence",
        "raw_json_heading": "Inspect Structured Output (Pydantic JSON)",
        "not_covered_badge": "Outside Curated Source Coverage — Honest Abstention",
        "grounded_badge": "Grounded in Verified Official Sources",
        "scope_box_title": "Exact Project Coverage (No Over-Claiming)",
        "scope_box_body": (
            "Jordan's National Service Register documents ~2,400 services (World Bank, Jan 2024) and "
            "over 1,500 service cards were uploaded to Sanad (World Bank ISR, Feb 2026), while "
            "jordan.gov.jo describes more than 550 digital services on Sanad. **This project does NOT "
            "cover the full register.** It covers **12 verified official documents across 6 related "
            "disability public services**, all checked live on **2026-12-30**."
        ),
        "remote_url_label": "Remote FastAPI URL (e.g., Kaggle + Ngrok URL)",
        "remote_token_label": "Bearer API Token (never hardcoded)",
    },
    "ar": {
        "title": "دليل الخدمات العامة في الأردن — حقوق وخدمات الأشخاص ذوي الإعاقة",
        "subtitle": (
            "دليل ذكي مبني على الاسترجاع الموثق (RAG) باللغتين العربية والإنجليزية لـ 6 خدمات حكومية "
            "رسمية مترابطة للأشخاص ذوي الإعاقة وأسرهم في الأردن."
        ),
        "privacy_banner": (
            "دليل معلوماتي فقط — تنبيه الخصوصية والسلامة: يُرجى عدم إدخال الرقم الوطني أو رقم الهاتف أو "
            "التقارير الطبية. هذا التطبيق لا يجمع أو يحفظ بيانات شخصية ولا يُصدر قرارات أهلية رسمية."
        ),
        "tab_ask": "اسأل الدليل",
        "tab_sources": "الخدمات المشمولة والمصادر الرسمية الموثقة",
        "sidebar_settings": "الإعدادات",
        "ui_language": "لغة الواجهة / Interface Language",
        "backend_label": "محرك التشغيل (Backend)",
        "service_filter_label": "تصفية حسب خدمة محددة (اختياري)",
        "all_services": "جميع الخدمات الست المشمولة",
        "quick_questions": "أسئلة تجريبية عامة (عربي / إنجليزي)",
        "ask_placeholder": "اكتب سؤالك بالعربية أو الإنجليزية (مثال: ما خطوات ووثائق الحصول على البطاقة التعريفية لذوي الإعاقة؟)",
        "ask_button": "ابحث في المصادر الرسمية",
        "summary_heading": "الإجابة المباشرة",
        "conflict_heading": "تحديثات رسمية وفروقات بين المصادر",
        "steps_heading": "خطوات التقديم الرسمية",
        "docs_heading": "الوثائق المطلوبة",
        "eligibility_heading": "نظرة عامة على الشروط (معلوماتي فقط)",
        "where_heading": "أين وكيف يتم التقديم",
        "fees_heading": "الرسوم والزمن المعياري",
        "caveats_heading": "تنبيهات وملاحظات هامة",
        "referral_heading": "الجهة الرسمية للمراجعة والتحقق",
        "citations_heading": "المصادر الرسمية الموثقة والأدلة النصية",
        "raw_json_heading": "عرض المخرج المهيكل (Pydantic JSON)",
        "not_covered_badge": "خارج نطاق المصادر الموثقة — امتناع صريح عن التخمين",
        "grounded_badge": "إجابة موثقة من مصادر حكومية رسمية",
        "scope_box_title": "التغطية الفعلية الدقيقة للمشروع",
        "scope_box_body": (
            "يوثق سجل الخدمات الوطني الأردني نحو 2,400 خدمة (البنك الدولي، كانون الثاني 2024)، وتم رفع "
            "أكثر من 1,500 بطاقة خدمة على منصة سند (تقرير البنك الدولي، شباط 2026)، بينما تذكر بوابة "
            "jordan.gov.jo أكثر من 550 خدمة رقمية على سند. **لا يدّعي هذا المشروع تغطية كامل السجل**؛ "
            "بل يغطي **12 وثيقة رسمية موثقة لـ 6 خدمات مترابطة للأشخاص ذوي الإعاقة** تم التحقق منها بتاريخ **2026-12-30**."
        ),
        "remote_url_label": "رابط خادم FastAPI البعيد (مثل Kaggle + Ngrok)",
        "remote_token_label": "رمز التحقق Bearer Token (لا يُحفظ في الشيفرة)",
    },
}

SAMPLE_QUESTIONS: dict[str, list[tuple[str, str]]] = {
    "en": [
        ("Disability ID Card — Steps, Documents & 2025 Updates", "How do I apply for Jordan's Disability Identification Card, what documents are required, and where are the evaluation centers now?"),
        ("Domestic Worker Exemption — 2026 Policy Update", "Do I have to wait for the Disability Identification Card to get a domestic worker recruitment exemption in Jordan?"),
        ("Civil Health Insurance — Eligibility, Fees & Coverage", "What are the eligibility requirements, fees, and medical coverage for Civil Health Insurance for persons with disabilities in Jordan?"),
        ("Vehicle Customs Exemption — Limits & Steps", "How do I apply for a vehicle customs exemption for persons with disabilities, and what are the engine size and 12,000 JOD limits?"),
        ("Workplace Discrimination Complaint — HCD Committee", "How can a worker with a disability file a workplace discrimination complaint in Jordan, and what are the employer hiring quotas?"),
        ("Vocational Training — Russeifa VTC Center", "What vocational training programs and monthly incentives does the Russeifa Vocational Rehabilitation Center offer?"),
        ("Out-of-Scope Honesty Test (Passport Renewal)", "How do I renew my Jordanian passport and pay traffic fines online?"),
    ],
    "ar": [
        ("البطاقة التعريفية — الخطوات والوثائق وتحديثات 2025/2026", "كيف أتقدم للحصول على البطاقة التعريفية للأشخاص ذوي الإعاقة في الأردن، وما هي الوثائق المطلوبة وأماكن لجان التقييم الحالية؟"),
        ("إعفاء عاملة المنزل — تحديث قرار مجلس الوزراء 2026", "هل يشترط إصدار البطاقة التعريفية للحصول على إعفاء استقدام عاملة منزل لذوي الإعاقة أم يكفي تقرير طبي؟"),
        ("التأمين الصحي المدني — الشروط والرسوم والتغطية", "ما هي شروط ورسوم وتغطية التأمين الصحي المدني للأشخاص ذوي الإعاقة وهل يشمل المرافق؟"),
        ("إعفاء المركبات — الخطوات وسقف المحرك و12 ألف دينار", "ما هي إجراءات ووثائق طلب إعفاء مركبة لذوي الإعاقة في دائرة الجمارك وما هو سقف سعة المحرك ومبلغ الإعفاء؟"),
        ("شكاوى التمييز في العمل ونسب التشغيل", "كيف يقدم شخص ذو إعاقة شكوى تمييز في العمل لدى لجنة تكافؤ الفرص وما هي نسب التشغيل الإلزامية في القطاع الخاص؟"),
        ("التدريب المهني — مركز الرصيفة", "ما هي برامج ومزايا مركز التأهيل والتشغيل المهني في الرصيفة للأشخاص ذوي الإعاقة؟"),
        ("اختبار خارج النطاق (تجديد جواز السفر)", "كيف أجدد جواز السفر الأردني وأدفع مخالفات السير عبر الإنترنت؟"),
    ],
}


def inject_css(rtl: bool) -> None:
    direction = "rtl" if rtl else "ltr"
    align = "right" if rtl else "left"
    border_side = "border-right" if rtl else "border-left"
    st.markdown(
        f"""
        <style>
        .stApp, .main, .block-container {{
            direction: {direction};
            text-align: {align};
        }}
        .hero-box {{
            background: linear-gradient(135deg, #0f3d3e 0%, #14535a 100%);
            color: #ffffff;
            padding: 1.4rem 1.6rem;
            border-radius: 14px;
            margin-bottom: 1rem;
        }}
        .hero-box h1 {{
            color: #ffffff !important;
            font-size: 1.75rem;
            margin-bottom: 0.35rem;
        }}
        .hero-box p {{
            color: #e6f4f1;
            font-size: 1.02rem;
            margin: 0;
        }}
        .privacy-banner {{
            background-color: #e6f4f7;
            color: #0b3b40 !important;
            {border_side}: 5px solid #0e7490;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            font-size: 0.95rem;
            margin-bottom: 1rem;
        }}
        .privacy-banner strong {{
            color: #0b3b40 !important;
        }}
        .conflict-card {{
            background-color: #fff8e6;
            color: #4a3000 !important;
            {border_side}: 5px solid #d97706;
            padding: 0.9rem 1.1rem;
            border-radius: 8px;
            margin-bottom: 0.75rem;
        }}
        .conflict-card strong, .conflict-card small {{
            color: #4a3000 !important;
        }}
        .answer-card {{
            background-color: #f8fafc;
            color: #0f172a !important;
            border: 1px solid #cbd5e1;
            {border_side}: 5px solid #0f766e;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        }}
        .answer-card h4, .answer-card p {{
            color: #0f172a !important;
            margin-top: 0.15rem;
        }}
        .badge-ok {{
            display: inline-block;
            background: #e6f6ee;
            color: #0f5132;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }}
        .badge-warn {{
            display: inline-block;
            background: #fef3c7;
            color: #92400e;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.85rem;
        }}
        .badge-service {{
            display: inline-block;
            background: #e0f2fe;
            color: #075985;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.84rem;
            margin: 0.15rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading multilingual FAISS index...")
def get_cached_rag() -> MultilingualRAGStore:
    rag = MultilingualRAGStore(get_settings())
    rag.load_or_build()
    return rag


@st.cache_resource(show_spinner="Initializing RAG backend & model...")
def get_cached_guide(backend_mode: str, hf_model_id: str, use_4bit: bool) -> JordanServiceGuide:
    base = get_settings()
    custom_settings = Settings(
        **{
            **base.__dict__,
            "llm_backend": backend_mode,
            "hf_model_id": hf_model_id,
            "hf_use_4bit": use_4bit,
        }
    )
    return JordanServiceGuide(settings=custom_settings, rag_store=get_cached_rag())


def query_remote_api(
    api_url: str,
    api_token: str,
    question: str,
    language: Literal["auto", "ar", "en"],
    service_filter: str | None,
) -> ServiceGuideResponse:
    endpoint = api_url.rstrip("/") + "/query"
    headers = {"Authorization": f"Bearer {api_token}"}
    payload = {
        "question": question,
        "language": language,
        "service_filter": service_filter,
        "top_k": 5,
    }
    resp = requests.post(endpoint, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    return ServiceGuideResponse.model_validate(resp.json())


def render_response(res: ServiceGuideResponse, t: dict[str, str], ui_lang: str) -> None:
    if res.privacy_warning:
        st.warning(res.privacy_warning)

    badge_html = (
        f"<span class='badge-ok'>✓ {t['grounded_badge']}</span>"
        if res.answered_from_sources
        else f"<span class='badge-warn'>⚠ {t['not_covered_badge']}</span>"
    )
    mode_tag = f"`{res.generation_mode}` | `{res.model_used}` | Relevance: `{res.top_relevance_score:.2f}`"
    st.markdown(f"{badge_html} &nbsp; {mode_tag}", unsafe_allow_html=True)

    if res.matched_services:
        chips = "".join(f"<span class='badge-service'>{svc}</span>" for svc in res.matched_services)
        st.markdown(chips, unsafe_allow_html=True)

    # Direct Summary Answer
    st.markdown(
        f"<div class='answer-card'><h4>{t['summary_heading']}</h4><p>{res.summary_answer}</p></div>",
        unsafe_allow_html=True,
    )

    # Distinctive Feature: Official Policy Updates & Source Conflicts
    if res.conflict_notices:
        st.subheader(f"⚠️ {t['conflict_heading']}")
        for notice in res.conflict_notices:
            st.markdown(
                f"<div class='conflict-card'><strong>{notice.topic}</strong><br/>{notice.summary}"
                f"<br/><small>Docs: {', '.join(notice.related_doc_ids)}</small></div>",
                unsafe_allow_html=True,
            )

    if res.answered_from_sources:
        col1, col2 = st.columns(2)
        with col1:
            if res.application_steps:
                st.markdown(f"#### 📋 {t['steps_heading']}")
                for idx, step in enumerate(res.application_steps, start=1):
                    st.markdown(f"{idx}. {step}")
            if res.eligibility_overview:
                st.markdown(f"#### 🧭 {t['eligibility_heading']}")
                for item in res.eligibility_overview:
                    st.markdown(f"- {item}")
            st.markdown(f"#### ⏱️ {t['fees_heading']}")
            st.info(res.fees_and_timeline)

        with col2:
            if res.required_documents:
                st.markdown(f"#### 📄 {t['docs_heading']}")
                for doc_item in res.required_documents:
                    st.markdown(f"- {doc_item}")
            if res.where_and_how_to_apply:
                st.markdown(f"#### 📍 {t['where_heading']}")
                for loc in res.where_and_how_to_apply:
                    st.markdown(f"- {loc}")
            if res.caveats:
                st.markdown(f"#### 🔎 {t['caveats_heading']}")
                for cav in res.caveats:
                    st.markdown(f"- {cav}")

    st.markdown(f"#### 🏛️ {t['referral_heading']}")
    st.success(res.official_agency_referral)

    # Verified Official Citations
    if res.citations:
        st.markdown(f"#### 🔗 {t['citations_heading']}")
        for cit in res.citations:
            status_label = "✅ Current" if cit.status == "current" else "⚠️ Partially Superseded / Check Update"
            with st.expander(f"[{cit.doc_id}] {cit.title} — {status_label}"):
                st.markdown(f"**Agency:** {cit.agency}")
                st.markdown(
                    f"**Document Date:** `{cit.document_date}` | **Verified Live:** `{cit.checked_date}`"
                )
                st.markdown(f"**Official URL:** [{cit.source_url}]({cit.source_url})")
                if cit.evidence_excerpt:
                    st.caption(f"Retrieved excerpt: {cit.evidence_excerpt}")

    st.caption(res.disclaimer)

    with st.expander(t["raw_json_heading"]):
        st.code(json.dumps(res.model_dump(), ensure_ascii=False, indent=2), language="json")


def main() -> None:
    settings = get_settings()
    manifest = load_manifest(settings.manifest_path)

    with st.sidebar:
        ui_lang_choice = st.radio(
            "Language / اللغة",
            options=["English", "العربية"],
            horizontal=True,
            index=0,
        )
        ui_lang: Literal["en", "ar"] = "ar" if ui_lang_choice == "العربية" else "en"
        t = STRINGS[ui_lang]

        st.divider()
        st.subheader(t["sidebar_settings"])

        backend_options = ["huggingface_local", "extractive_demo", "remote_api"]
        default_idx = (
            backend_options.index(settings.llm_backend)
            if settings.llm_backend in backend_options
            else 0
        )
        backend_mode = st.selectbox(
            t["backend_label"],
            options=backend_options,
            index=default_idx,
            help=(
                "huggingface_local runs a HuggingFace Instruct LLM (e.g., Qwen2.5-3B-Instruct 4-bit "
                "on local GPU or Mistral-Nemo on Kaggle); extractive_demo runs CPU-only FAISS retrieval "
                "without LLM weights; remote_api calls a FastAPI server (e.g., Kaggle + Ngrok)."
            ),
        )

        hf_model_id = settings.hf_model_id
        use_4bit = settings.hf_use_4bit
        remote_url = settings.remote_api_url
        remote_token = ""

        if backend_mode == "huggingface_local":
            hf_model_id = st.text_input("HF Model ID", value=settings.hf_model_id)
            use_4bit = st.checkbox("Use 4-bit quantization (BitsAndBytes)", value=settings.hf_use_4bit)
        elif backend_mode == "remote_api":
            remote_url = st.text_input(t["remote_url_label"], value=settings.remote_api_url)
            remote_token = st.text_input(t["remote_token_label"], type="password")

        service_choices: list[tuple[str | None, str]] = [(None, t["all_services"])]
        for svc in manifest["services"]:
            label = svc["name_ar"] if ui_lang == "ar" else svc["name_en"]
            service_choices.append((svc["service_id"], label))
        selected_svc_tuple = st.selectbox(
            t["service_filter_label"],
            options=service_choices,
            format_func=lambda x: x[1],
        )
        service_filter = selected_svc_tuple[0]

        st.divider()
        st.caption(
            f"Corpus: {len(manifest['documents'])} official docs | "
            f"6 services | Verified: {manifest['checked_date']}"
        )

    inject_css(rtl=(ui_lang == "ar"))

    st.markdown(
        f"<div class='hero-box'><h1>🏛️ {t['title']}</h1><p>{t['subtitle']}</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='privacy-banner'>🛡️ <strong>{t['privacy_banner']}</strong></div>",
        unsafe_allow_html=True,
    )

    tab_ask, tab_sources = st.tabs([t["tab_ask"], t["tab_sources"]])

    with tab_ask:
        st.markdown(f"**{t['quick_questions']}**")
        samples = SAMPLE_QUESTIONS[ui_lang]
        cols = st.columns(2)
        if "question_input" not in st.session_state:
            st.session_state["question_input"] = ""

        for idx, (label, q_text) in enumerate(samples):
            if cols[idx % 2].button(label, key=f"sample_{ui_lang}_{idx}", use_container_width=True):
                st.session_state["question_input"] = q_text

        question = st.text_area(
            label=t["tab_ask"],
            value=st.session_state["question_input"],
            placeholder=t["ask_placeholder"],
            height=90,
            label_visibility="collapsed",
        )

        if st.button(t["ask_button"], type="primary"):
            if not question.strip():
                st.warning("Please enter a question." if ui_lang == "en" else "يرجى إدخال سؤال أولاً.")
            else:
                with st.spinner(
                    "Searching official sources & structuring guidance..."
                    if ui_lang == "en"
                    else "جارٍ البحث في المصادر الرسمية وتنسيق الإجابة..."
                ):
                    try:
                        if backend_mode == "remote_api":
                            if not remote_token.strip():
                                st.error("Enter the API Bearer token in the sidebar to call remote_api.")
                                st.stop()
                            response = query_remote_api(
                                api_url=remote_url,
                                api_token=remote_token,
                                question=question,
                                language="auto",
                                service_filter=service_filter,
                            )
                        else:
                            guide = get_cached_guide(backend_mode, hf_model_id, use_4bit)
                            response = guide.answer(
                                question=question,
                                preferred_language="auto",
                                service_filter=service_filter,
                            )
                        st.session_state["last_response"] = response
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Error generating guidance: {exc}")

        if "last_response" in st.session_state:
            st.divider()
            render_response(st.session_state["last_response"], t, ui_lang)

    with tab_sources:
        st.info(f"**{t['scope_box_title']}**\n\n{t['scope_box_body']}")
        st.subheader("6 Covered Public Services" if ui_lang == "en" else "الخدمات الست المشمولة في الدليل")
        for svc in manifest["services"]:
            name = svc["name_ar"] if ui_lang == "ar" else svc["name_en"]
            agency = svc["primary_agency_ar"] if ui_lang == "ar" else svc["primary_agency_en"]
            st.markdown(f"- **{name}** — *{agency}*")

        st.divider()
        st.subheader(
            "12 Curated Official Sources (Verified 2026-12-30)"
            if ui_lang == "en"
            else "12 وثيقة رسمية موثقة (تم التحقق بتاريخ 2026-12-30)"
        )
        for doc in manifest["documents"]:
            title = doc["title_ar"] if ui_lang == "ar" else doc["title_en"]
            agency = doc["agency_ar"] if ui_lang == "ar" else doc["agency_en"]
            note = doc["conflict_note_ar"] if ui_lang == "ar" else doc["conflict_note_en"]
            badge = "🟢 Current" if doc["status"] == "current" else "🟠 Partially Superseded"
            with st.expander(f"[{doc['doc_id']}] {title} ({badge})"):
                st.markdown(f"**Agency:** {agency}")
                st.markdown(f"**Document Date:** `{doc['document_date']}` | **Checked Date:** `{doc['checked_date']}`")
                st.markdown(f"**Official Source:** [{doc['source_url']}]({doc['source_url']})")
                if doc.get("secondary_url"):
                    st.markdown(f"**Secondary Official Link:** [{doc['secondary_url']}]({doc['secondary_url']})")
                if note:
                    st.warning(note)


if __name__ == "__main__":
    main()
