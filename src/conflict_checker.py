"""Cross-document freshness and policy-conflict detector (distinctive feature).

Inspects the retrieved official chunks and deterministically surfaces known
discrepancies or recent policy updates across Jordanian agencies (e.g., 2022 vs.
2025 ID card instructions, IFH vs. older evaluation centers/phones, and the 2026
Cabinet domestic-worker medical report exemption).
"""

from __future__ import annotations

from typing import Literal

from langchain_core.documents import Document

from src.schemas import SourceConflictNotice


CONFLICT_RULES: dict[str, dict[str, dict[str, str]]] = {
    "id_card_locations_portal_fees": {
        "en": {
            "topic": "Updated 2025/2026 ID Card Rules vs. Older Published Pages",
            "severity": "high",
            "summary": (
                "Official sources reflect major 2025/2026 updates: (1) The 2025 Instructions "
                "(effective Nov 29, 2025) repealed the 2022 Instructions No. 3, expanded accepted "
                "initial medical report issuers to include MoH Comprehensive Health Centers and "
                "HCD-accredited private hospitals, and omitted the 2/3/5 JOD fee article that still "
                "appears on HCD's older FAQ page; (2) Evaluation centers moved to Institute for Family "
                "Health (IFH) hubs in Sweileh/Amman (0790600445), Irbid (0790600446), and Karak/Al-Thaniyah "
                "(0790600447), hotline 0792299911 (Sun-Thu 8:00-16:00), superseding older Arjan/Al-Rabba "
                "locations and phone 065663131 from the Dec 2023 MoL bulletin; (3) HCD's main page lists "
                "https://eservices.hcd.gov.jo/HCD/LoginPage while older pages list https://www.hcd.jo, "
                "and HCD announced work to unify applications into Sanad. Verify current fees and portal "
                "access with HCD/IFH before applying."
            ),
        },
        "ar": {
            "topic": "تحديثات البطاقة التعريفية (2025/2026) مقارنةً بصفحات ونشرات سابقة",
            "severity": "high",
            "summary": (
                "تظهر فروقات مهمة بين المصادر الرسمية الأقدم والأحدث: (1) ألغت تعليمات 2025 (السارية منذ "
                "29-11-2025) تعليمات 2022 رقم (3)، ووسّعت جهات التقرير الطبي الأولي لتشمل المراكز الصحية "
                "الشاملة والمستشفيات الخاصة المعتمدة من المجلس، ولم تتضمن مادة الرسوم (2/3/5 دنانير) التي "
                "لا تزال ظاهرة في صفحة الأسئلة الشائعة القديمة؛ (2) انتقلت مقار التقييم إلى مراكز معهد العناية "
                "بصحة الأسرة في صويلح/عمان (0790600445) وإربد (0790600446) والكرك/الثنية (0790600447) والخط الساخن "
                "0792299911 (الأحد-الخميس 8:00-4:00) بدلاً من المواقع القديمة والرقم 065663131 في نشرة 2023؛ "
                "(3) تشير الصفحة المحدثة لرابط https://eservices.hcd.gov.jo/HCD/LoginPage بينما تذكر صفحات سابقة "
                "https://www.hcd.jo مع عمل جارٍ لتوحيد التقديم عبر تطبيق سند. يُنصح بالتحقق الهاتفي قبل المراجعة."
            ),
        },
    },
    "domestic_worker_card_requirement": {
        "en": {
            "topic": "2026 Cabinet Policy Update: Domestic Worker Exemption Without Waiting for ID Card",
            "severity": "high",
            "summary": (
                "While earlier bulletins (e.g., Dec 2023 MoL bulletin) listed domestic worker exemption as "
                "a service using the ID Card, Jordan's Cabinet approved in 2026 allowing persons with "
                "disabilities to obtain or renew domestic worker recruitment exemptions via MoSD directorates "
                "using a recent 2026 medical report from a District Medical Committee or the Jabal Al-Hussein "
                "Disability Diagnosis Center — without waiting for the Disability ID Card. Full household "
                "income/property conditions must still be confirmed with MoSD and MoL."
            ),
        },
        "ar": {
            "topic": "تحديث قرار مجلس الوزراء (2026): إعفاء عاملة المنزل دون انتظار البطاقة التعريفية",
            "severity": "high",
            "summary": (
                "خلافاً لما ورد في نشرات سابقة حول ربط إعفاء عاملة المنزل بالبطاقة التعريفية، وافق مجلس "
                "الوزراء في عام 2026 على اعتماد تقرير طبي حديث (صادر خلال 2026 عن اللجان الطبية اللوائية "
                "أو مركز تشخيص الإعاقات في جبل الحسين) عبر مديريات التنمية الاجتماعية للحصول على الإعفاء أو "
                "تجديده دون اشتراط إصدار البطاقة التعريفية. يجب التحقق من الشروط المالية والأسرية التفصيلية "
                "لدى مديرية التنمية الاجتماعية ووزارة العمل."
            ),
        },
    },
    "vehicle_exemption_card_vs_reports": {
        "en": {
            "topic": "Vehicle Exemption: 2023 Customs Card Medical-Report Requirement vs. 2025 ID Card Rules",
            "severity": "medium",
            "summary": (
                "Jordan Customs' March 2023 Service Card (QPS-120-03-01) still lists original certified "
                "medical committee reports as required attachments, whereas HCD's 2025 ID Card Instructions "
                "(Art. 9/b) state the ID Card substitutes for official medical reports subject to each "
                "agency's statutory rules. Additionally, Bylaw No. 50 of 2020 dates from March 2020; confirm "
                "current digital ID card acceptance and any post-2020 electric-vehicle amendments directly "
                "with Jordan Customs (+962 6 4623186)."
            ),
        },
        "ar": {
            "topic": "إعفاء المركبات: تقارير اللجان الطبية في بطاقة 2023 مقارنةً بتعليمات البطاقة التعريفية 2025",
            "severity": "medium",
            "summary": (
                "تطلب بطاقة خدمة الجمارك الصادرة في آذار 2023 تقارير اللجان الطبية الأصلية والمصدقة، بينما "
                "تنص المادة (9/ب) من تعليمات البطاقة التعريفية لسنة 2025 على أن البطاقة تقوم مقام التقارير "
                "الطبية مع استيفاء سائر الشروط. كما يعود النظام المعدّل رقم (50) لعام 2020؛ لذا يُنصح بالتحقق "
                "مباشرة من دائرة الجمارك (+962 6 4623186) حول اعتماد البطاقة الرقمية وأي تعديلات لاحقة للسيارات الكهربائية."
            ),
        },
    },
}


def detect_source_conflicts(
    retrieved_docs: list[Document],
    language: Literal["ar", "en"],
) -> list[SourceConflictNotice]:
    """Detect freshness/conflict notices relevant to the retrieved official chunks."""
    grouped_docs: dict[str, list[str]] = {}
    partially_superseded_docs: list[Document] = []

    for doc in retrieved_docs:
        meta = doc.metadata or {}
        doc_id = str(meta.get("doc_id", ""))
        cgroup = meta.get("conflict_group")
        if cgroup:
            grouped_docs.setdefault(str(cgroup), [])
            if doc_id and doc_id not in grouped_docs[str(cgroup)]:
                grouped_docs[str(cgroup)].append(doc_id)
        if meta.get("status") == "partially_superseded":
            partially_superseded_docs.append(doc)

    notices: list[SourceConflictNotice] = []
    seen_groups: set[str] = set()

    for group_key, doc_ids in grouped_docs.items():
        if group_key in CONFLICT_RULES and group_key not in seen_groups:
            seen_groups.add(group_key)
            rule = CONFLICT_RULES[group_key][language]
            notices.append(
                SourceConflictNotice(
                    topic=rule["topic"],
                    severity=rule["severity"],  # type: ignore[arg-type]
                    summary=rule["summary"],
                    related_doc_ids=doc_ids,
                )
            )

    # Also surface document-specific freshness note for Dec 2023 MoL VTC bulletin if retrieved alone
    for doc in partially_superseded_docs:
        meta = doc.metadata or {}
        doc_id = str(meta.get("doc_id", ""))
        if doc_id == "MOL-BULLETIN-2023" and "id_card_locations_portal_fees" not in seen_groups:
            note = str(meta.get(f"conflict_note_{language}", "")).strip()
            if note:
                notices.append(
                    SourceConflictNotice(
                        topic=(
                            "تاريخ النشرة الرسمية (كانون الأول 2023)"
                            if language == "ar"
                            else "Source Freshness Notice (December 2023 Bulletin)"
                        ),
                        severity="info",
                        summary=note,
                        related_doc_ids=[doc_id],
                    )
                )
                break

    return notices
