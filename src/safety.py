"""Language detection, privacy PII redaction, and sensitive-domain guardrails.

This application is an information guide only: it never stores medical records,
National IDs, or personal details and never makes official eligibility decisions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")

# Jordanian National ID (10 digits, commonly starting with 1, 2, or 9)
NATIONAL_ID_RE = re.compile(r"(?<!\d)(?:[129]\d{9})(?!\d)")
# Jordanian phone numbers (mobile 077/078/079 or +962...)
PHONE_RE = re.compile(r"(?:\+962|00962|0)7[789]\d{7}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Known official public hotlines that MUST NOT be treated as user PII
PUBLIC_OFFICIAL_PHONES = {
    "0792299911",
    "0790600445",
    "0790600446",
    "0790600447",
}


@dataclass(frozen=True)
class SafetyCheckResult:
    sanitized_query: str
    language: Literal["ar", "en"]
    pii_detected: bool
    pii_types: list[str]
    privacy_warning: str | None
    personal_eligibility_request: bool
    has_domain_anchor: bool


DOMAIN_ANCHOR_PATTERNS = [
    # Core disability & HCD terminology (EN & AR)
    r"\b(?:disab\w*|hcd|ifh|handicap\w*|impair\w*|special needs|rehab\w*|accessibility|reasonable accommodation)\b",
    r"(?:اعاق|إعاق|معاق|المجلس الاعلى|المجلس الأعلى|احتياجات خاص|تاهيل|تأهيل|امكانية الوصول|إمكانية الوصول|ترتيبات تيسير)",
    # Specific conditions in 2025 classification / Customs / VTC
    r"\b(?:autism|down syndrome|blind\w*|deaf\w*|hearing|visual|cochlear|epilepsy|multiple sclerosis|cerebral palsy|adhd|short stature|amputation|wheelchair|prosthe\w*)\b",
    r"(?:توحد|داون|كف البصر|مكفوف|ضعف بصر|صمم|سمعي|بصري|حركي|ذهني|نفسي|عصبي|قوقعة|سماعات|شلل|صرع|تصلب لويحي|قصر القام|اطراف صناعي|أطراف صناعي|علاج طبيعي|نطق)",
    # Covered service-specific anchors (ID Card, Civil Health Insurance, Vehicle Exemption, Domestic Worker, EOC/Work Rights, Russeifa VTC)
    r"\b(?:identification card|id card|civil health insurance|vehicle exemption|customs exemption|domestic worker|equal opportunities|workplace discrimination|hiring quota|russeifa|vocational|vtc|bylaw\s*(?:27|35|50)|law\s*(?:no\.?\s*)?20|qps-120|sweileh|karak|irbid|sanad)\b",
    r"(?:بطاق[ةه]\s*(?:ال)?تعريفي|التامين الصحي|التأمين الصحي|تامين صحي|تأمين صحي|اعفاء\s*مركب|إعفاء\s*مركب|اعفاء\s*سيار|إعفاء\s*سيار|جمرك|جمارك|عامل[ةه]\s*منزل|عاملات\s*المنازل|استقدام|لجن[ةه]\s*تكافؤ|تكافؤ\s*الفرص|تمييز\s*في\s*العمل|شكاوى\s*العمل|شكوى\s*عمل|نسب[ةه]?\s*التشغيل|اجراء\s*تاديبي|إجراء\s*تأديبي|رصيف[ةه]|التدريب\s*المهني|معهد\s*العناية|لجان\s*التشخيص|تشخيص\s*الاعاق|جبل\s*الحسين|اللجان\s*الطبية\s*اللوائية|صويلح|نظام\s*(?:27|35|50)|قانون\s*(?:رقم\s*)?20|الامير\s*حمز|الأمير\s*حمز|الحسين\s*للسرطان|12000|12,000|2000\s*سي\s*سي|70\s*دينار|0792299911|079060044)",
]


def query_has_domain_anchor(text: str) -> bool:
    """Return True if query references disability services or any of the 6 covered services."""
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in DOMAIN_ANCHOR_PATTERNS)


PERSONAL_DECISION_PATTERNS = [
    r"\b(?:do i qualify|am i eligible|approve my|my medical report|my diagnosis|my mri|my child'?s iq)\b",
    r"(?:هل أستحق|هل أنا مؤهل|هل ابني مؤهل|تقريري الطبي|تشخيصي الطبي|هل أقبل|هل يحق لي شخصياً)",
]


def detect_language(text: str) -> Literal["ar", "en"]:
    """Detect whether the user query is predominantly Arabic or English."""
    arabic_chars = len(ARABIC_CHAR_RE.findall(text))
    latin_chars = len(re.findall(r"[A-Za-z]", text))
    return "ar" if arabic_chars >= latin_chars and arabic_chars > 0 else "en"


def check_and_sanitize_query(raw_query: str) -> SafetyCheckResult:
    """Redact accidental personal identifiers before retrieval or LLM inference."""
    language = detect_language(raw_query)
    sanitized = raw_query.strip()
    pii_types: list[str] = []

    if NATIONAL_ID_RE.search(sanitized):
        sanitized = NATIONAL_ID_RE.sub("[REDACTED_ID]", sanitized)
        pii_types.append("national_id")

    def _replace_phone(match: re.Match[str]) -> str:
        val = match.group(0)
        if val in PUBLIC_OFFICIAL_PHONES:
            return val
        pii_types.append("phone_number")
        return "[REDACTED_PHONE]"

    sanitized = PHONE_RE.sub(_replace_phone, sanitized)

    if EMAIL_RE.search(sanitized):
        sanitized = EMAIL_RE.sub("[REDACTED_EMAIL]", sanitized)
        pii_types.append("email")

    # Deduplicate pii_types while preserving order
    pii_types = list(dict.fromkeys(pii_types))
    pii_detected = bool(pii_types)

    privacy_warning: str | None = None
    if pii_detected:
        if language == "ar":
            privacy_warning = (
                "تنبيه خصوصية: تم إخفاء بيانات شخصية محتملة (مثل الرقم الوطني أو رقم الهاتف أو البريد الإلكتروني) "
                "تلقائياً قبل معالجة سؤالك. هذا التطبيق دليل معلوماتي فقط ولا يجمع أو يحفظ أي بيانات شخصية أو تقارير طبية."
            )
        else:
            privacy_warning = (
                "Privacy notice: Potential personal identifiers (such as a National ID, phone number, or email) "
                "were automatically redacted before processing. This app is an information guide only and does "
                "not request or store personal details or medical records."
            )

    personal_decision = any(
        re.search(pat, raw_query, flags=re.IGNORECASE) for pat in PERSONAL_DECISION_PATTERNS
    )

    return SafetyCheckResult(
        sanitized_query=sanitized,
        language=language,
        pii_detected=pii_detected,
        pii_types=pii_types,
        privacy_warning=privacy_warning,
        personal_eligibility_request=personal_decision,
        has_domain_anchor=query_has_domain_anchor(sanitized),
    )


def get_information_only_disclaimer(language: Literal["ar", "en"]) -> str:
    """Standard non-eligibility-decision disclaimer shown with every response."""
    if language == "ar":
        return (
            "تنبيه: هذه الإجابة دليل معلوماتي يستند فقط إلى المصادر الرسمية الموثقة في قاعدة المعرفة، "
            "ولا تُعد قراراً رسمياً بالأهلية أو استشارة طبية أو قانونية. للتأكد من حالتك أو الإجراءات المحدّثة، "
            "يرجى مراجعة الجهة الحكومية المختصة مباشرة."
        )
    return (
        "Disclaimer: This response is an informational guide grounded solely in the curated official sources "
        "in this project. It is not an official eligibility decision, medical opinion, or legal advice. "
        "Always confirm case-specific requirements directly with the relevant Jordanian agency."
    )
