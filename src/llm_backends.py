"""LLM inference backends for the Jordan Disability Public Services Guide.

Supports:
1. `LocalHuggingFaceLLM` (LangChain `LLM` wrapper around HuggingFace Transformers
   with optional 4-bit NF4 `BitsAndBytesConfig` quantization).
2. `OpenAICompatibleLLM` for optional local/remote OpenAI-compatible servers.
3. `synthesize_extractive_answer` — transparent zero-GPU fallback that structures
   verified retrieved passages without inventing LLM claims.
"""

from __future__ import annotations

import re
from typing import Any, Literal

import requests
from langchain_core.documents import Document
from langchain_core.language_models.llms import LLM

from src.config import Settings, get_settings
from src.schemas import LLMServiceAnswer


class LocalHuggingFaceLLM(LLM):
    """LangChain LLM wrapper around HuggingFace Transformers with optional 4-bit quantization."""

    model_id: str
    use_4bit: bool = True
    max_new_tokens: int = 900
    temperature: float = 0.1
    hf_token: str = ""

    _tokenizer: Any = None
    _model: Any = None

    @property
    def _llm_type(self) -> str:
        return "local_huggingface_causal_lm"

    def load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        token_arg = self.hf_token or None
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            token=token_arg,
            use_fast=True,
        )
        if self._tokenizer.pad_token is None and self._tokenizer.eos_token is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        has_cuda = torch.cuda.is_available()
        load_kwargs: dict[str, Any] = {"token": token_arg}

        if has_cuda and self.use_4bit:
            try:
                from transformers import BitsAndBytesConfig

                compute_dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                load_kwargs["device_map"] = "auto"
            except Exception:
                load_kwargs["dtype"] = torch.float16
                load_kwargs["device_map"] = "auto"
        elif has_cuda:
            load_kwargs["dtype"] = torch.float16
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["dtype"] = torch.float32

        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                use_kernels=False,
                **load_kwargs,
            ).eval()
        except TypeError:
            # Compatibility fallback for transformers 4.x (no use_kernels / uses torch_dtype)
            if "dtype" in load_kwargs:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs).eval()

    def _call(self, prompt: str, stop: list[str] | None = None, **kwargs: Any) -> str:
        import torch

        self.load()
        assert self._tokenizer is not None and self._model is not None

        # Use model chat template when available (Mistral / Qwen / Llama Instruct)
        if hasattr(self._tokenizer, "apply_chat_template") and self._tokenizer.chat_template:
            messages = [
                {
                    "role": "system",
                    "content": "You are a strict evidence-grounded Jordan public services guide. Output ONLY valid JSON.",
                },
                {"role": "user", "content": prompt},
            ]
            formatted = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted = prompt

        inputs = self._tokenizer(formatted, return_tensors="pt", truncation=False)
        device = next(self._model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
        }
        if self.temperature > 0.05:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = 0.9
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            outputs = self._model.generate(**inputs, **gen_kwargs)

        new_tokens = outputs[0][input_len:]
        decoded = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if torch.cuda.is_available():
            del inputs, outputs
            torch.cuda.empty_cache()
        return decoded


class OpenAICompatibleLLM(LLM):
    """Optional LangChain LLM wrapper for any OpenAI-compatible chat endpoint."""

    api_base: str
    api_key: str
    model_name: str
    temperature: float = 0.1
    max_tokens: int = 900

    @property
    def _llm_type(self) -> str:
        return "openai_compatible_chat"

    def _call(self, prompt: str, stop: list[str] | None = None, **kwargs: Any) -> str:
        url = self.api_base.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict evidence-grounded Jordan public services guide. Output ONLY valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=90)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


def _extract_bullets_matching(texts: list[str], keywords: tuple[str, ...], limit: int = 6) -> list[str]:
    items: list[str] = []
    for txt in texts:
        for raw_line in txt.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("["):
                continue
            clean = re.sub(r"^[-*•\d.)]+\s*", "", line).strip()
            if len(clean) < 12:
                continue
            low = clean.lower()
            if any(kw in low for kw in keywords):
                if clean not in items:
                    items.append(clean)
            if len(items) >= limit:
                return items
    return items


def synthesize_extractive_answer(
    question: str,
    retrieved_hits: list[tuple[Document, float]],
    language: Literal["ar", "en"],
) -> LLMServiceAnswer:
    """Zero-GPU extractive fallback strictly structuring retrieved official passages.

    Clearly tagged as `extractive_demo` so users always know no generative LLM ran.
    """
    if not retrieved_hits:
        return LLMServiceAnswer(
            answered_from_sources=False,
            matched_services=[],
            summary_answer=(
                "لم يتم العثور على مصادر رسمية مطابقة في قاعدة المعرفة الحالية للإجابة عن هذا السؤال."
                if language == "ar"
                else "No matching official passages were found in the curated knowledge base for this question."
            ),
            official_agency_referral=(
                "يرجى مراجعة بوابة سند (https://www.sanad.gov.jo) أو المجلس الأعلى لحقوق الأشخاص ذوي الإعاقة (https://hcd.gov.jo)."
                if language == "ar"
                else "Please check Sanad (https://www.sanad.gov.jo) or the Higher Council for the Rights of Persons with Disabilities (https://hcd.gov.jo)."
            ),
            cited_doc_ids=[],
        )

    docs = [d for d, _ in retrieved_hits]
    texts = [d.page_content for d in docs]
    doc_ids = list(dict.fromkeys(str(d.metadata.get("doc_id", "")) for d in docs if d.metadata.get("doc_id")))
    services = list(
        dict.fromkeys(
            str(d.metadata.get("title_ar" if language == "ar" else "title_en", ""))
            for d in docs
            if d.metadata.get("title_en")
        )
    )[:3]

    # Pick language-appropriate lines from top retrieved passages
    ar_re = re.compile(r"[\u0600-\u06FF]")
    lang_filtered_texts: list[str] = []
    for t in texts:
        chosen_lines = []
        for line in t.splitlines():
            has_ar = bool(ar_re.search(line))
            if (language == "ar" and has_ar) or (language == "en" and not has_ar):
                chosen_lines.append(line)
        lang_filtered_texts.append("\n".join(chosen_lines) if chosen_lines else t)

    steps = _extract_bullets_matching(
        lang_filtered_texts,
        ("تقديم", "الدخول", "إرسال", "مراجعة", "رسالة", "submit", "apply", "online", "step", "interview", "sms", "portal", "committee"),
        limit=5,
    )
    documents = _extract_bullets_matching(
        lang_filtered_texts,
        ("تقرير طبي", "هوية", "دفتر العائلة", "جواز سفر", "صورة", "وثائق", "report", "civil id", "family book", "passport", "photo", "document"),
        limit=5,
    )
    where = _extract_bullets_matching(
        lang_filtered_texts,
        ("http", "079", "5507373", "4623186", "5802666", "صويلح", "إربد", "الكرك", "سند", "معهد", "جمارك", "sanad", "sweileh", "irbid", "karak", "customs", "hotline", "center"),
        limit=5,
    )
    eligibility = _extract_bullets_matching(
        lang_filtered_texts,
        ("يشترط", "أردني", "24", "إعاقة", "تأمين", "eligible", "jordanian", "permanent", "month", "must hold", "quota", "4%"),
        limit=4,
    )
    fees_lines = _extract_bullets_matching(
        lang_filtered_texts,
        ("دينار", "رسوم", "مجانية", "لا يوجد", "يوم", "سنوات", "jod", "fee", "free", "days", "years"),
        limit=3,
    )

    top_snippet = ""
    for line in lang_filtered_texts[0].splitlines():
        s = re.sub(r"^[-*•#\d.)]+\s*", "", line).strip()
        s = s.replace("**", "").replace("`", "")
        if len(s) >= 35 and not s.startswith("["):
            top_snippet = s
            break

    if language == "ar":
        summary = (
            f"استناداً إلى المصادر الرسمية المسترجعة ({', '.join(doc_ids[:3])}): {top_snippet}"
            if top_snippet
            else f"تم العثور على مصادر رسمية ذات صلة ({', '.join(doc_ids[:3])}). راجع التفاصيل والمصادر أدناه."
        )
        fees_str = " | ".join(fees_lines) if fees_lines else "غير محدد بشكل كامل في المقاطع المسترجعة؛ يرجى مراجعة الجهة الرسمية."
        referral = (
            "للتأكد الرسمي من الإجراءات المحدثة أو البت في حالتك، تواصل مع الجهة المختصة المذكورة في المصادر "
            "(المجلس الأعلى لحقوق الأشخاص ذوي الإعاقة: +962 6 5507373، أو خط البطاقة/معهد العناية بصحة الأسرة: 0792299911)."
        )
    else:
        summary = (
            f"Based on the retrieved official sources ({', '.join(doc_ids[:3])}): {top_snippet}"
            if top_snippet
            else f"Relevant official guidance was retrieved from {', '.join(doc_ids[:3])}. Review the structured details and citations below."
        )
        fees_str = " | ".join(fees_lines) if fees_lines else "Not explicitly specified in the retrieved passages; verify with the official agency."
        referral = (
            "For authoritative confirmation or case-specific decisions, contact the relevant agency listed in the citations "
            "(HCD main switchboard: +962 6 5507373; IFH ID Card hotlines: 0792299911 / 0790600445-7)."
        )

    return LLMServiceAnswer(
        answered_from_sources=True,
        matched_services=services,
        summary_answer=summary,
        eligibility_overview=eligibility,
        application_steps=steps,
        required_documents=documents,
        where_and_how_to_apply=where,
        fees_and_timeline=fees_str,
        caveats=[],
        official_agency_referral=referral,
        cited_doc_ids=doc_ids,
    )


def create_llm_backend(settings: Settings | None = None) -> tuple[LLM | None, str, str]:
    """Instantiate configured LLM backend. Returns (llm_or_none, mode_name, model_label)."""
    cfg = settings or get_settings()
    mode = cfg.llm_backend.lower()

    if mode == "huggingface_local":
        llm = LocalHuggingFaceLLM(
            model_id=cfg.hf_model_id,
            use_4bit=cfg.hf_use_4bit,
            max_new_tokens=cfg.hf_max_new_tokens,
            temperature=cfg.hf_temperature,
            hf_token=cfg.hf_token,
        )
        quant_tag = " (4-bit BnB)" if cfg.hf_use_4bit else ""
        return llm, "huggingface_local", f"{cfg.hf_model_id}{quant_tag}"

    if mode == "openai_compatible":
        if not (cfg.llm_api_base and cfg.llm_api_key and cfg.llm_api_model):
            raise ValueError(
                "LLM_BACKEND=openai_compatible requires LLM_API_BASE, LLM_API_KEY, and LLM_API_MODEL."
            )
        llm = OpenAICompatibleLLM(
            api_base=cfg.llm_api_base,
            api_key=cfg.llm_api_key,
            model_name=cfg.llm_api_model,
            temperature=cfg.hf_temperature,
            max_tokens=cfg.hf_max_new_tokens,
        )
        return llm, "openai_compatible", cfg.llm_api_model

    if mode == "extractive_demo":
        return None, "extractive_demo", "extractive-rag-no-llm"

    raise ValueError(
        f"Unsupported LLM_BACKEND='{cfg.llm_backend}'. "
        "Choose one of: huggingface_local, openai_compatible, extractive_demo."
    )
