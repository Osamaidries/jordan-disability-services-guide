"""Bilingual RAG retrieval + live GPU HuggingFace LLM evaluation script.

Runs a 14-question benchmark (12 in-scope Arabic & English questions across all
6 curated services + 2 out-of-scope abstention tests) and optionally evaluates
live end-to-end HuggingFace LLM + PydanticOutputParser generation on GPU.
Saves transparent, verifiable metrics to `docs/evaluation_results.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.rag_pipeline import MultilingualRAGStore
from src.safety import check_and_sanitize_query
from src.service_guide import JordanServiceGuide

EVAL_QUESTIONS = [
    # 12 in-scope bilingual questions (2 per service: 1 EN + 1 AR)
    {
        "id": "Q01",
        "lang": "en",
        "in_scope": True,
        "expected_service": "disability_id_card",
        "expected_conflict": True,
        "question": "How do I apply for Jordan's Disability Identification Card, what documents are required under the 2025 instructions, and where are the evaluation centers?",
    },
    {
        "id": "Q02",
        "lang": "ar",
        "in_scope": True,
        "expected_service": "disability_id_card",
        "expected_conflict": True,
        "question": "ما شروط ووثائق الحصول على البطاقة التعريفية للأشخاص ذوي الإعاقة، وهل تتوفر زيارة منزلية للإعاقات الشديدة؟",
    },
    {
        "id": "Q03",
        "lang": "en",
        "in_scope": True,
        "expected_service": "civil_health_insurance",
        "expected_conflict": False,
        "question": "What are the eligibility criteria, card fees, validity period, and hospital coverage for Civil Health Insurance for persons with disabilities?",
    },
    {
        "id": "Q04",
        "lang": "ar",
        "in_scope": True,
        "expected_service": "civil_health_insurance",
        "expected_conflict": False,
        "question": "كم رسوم بطاقة التأمين الصحي المدني للأشخاص ذوي الإعاقة، وما هي قواعد أجور المرافق والتحويل لمستشفى الأمير حمزة أو مركز الحسين للسرطان؟",
    },
    {
        "id": "Q05",
        "lang": "en",
        "in_scope": True,
        "expected_service": "vehicle_customs_exemption",
        "expected_conflict": True,
        "question": "What are the steps, engine size limits, 12,000 JOD ceiling, and authorized driver rules for a disability vehicle customs exemption in Jordan?",
    },
    {
        "id": "Q06",
        "lang": "ar",
        "in_scope": True,
        "expected_service": "vehicle_customs_exemption",
        "expected_conflict": True,
        "question": "ما هي إجراءات طلب إعفاء مركبات ذوي الإعاقة في الجمارك، وكم مدة الانتظار لإعادة التقديم في حال الرفض أو استبدال المركبة؟",
    },
    {
        "id": "Q07",
        "lang": "en",
        "in_scope": True,
        "expected_service": "domestic_worker_exemption",
        "expected_conflict": True,
        "question": "Do persons with disabilities have to wait for the Disability Identification Card to get a domestic worker recruitment exemption in Jordan?",
    },
    {
        "id": "Q08",
        "lang": "ar",
        "in_scope": True,
        "expected_service": "domestic_worker_exemption",
        "expected_conflict": True,
        "question": "هل يمكن الحصول على إعفاء استقدام عاملة منزل بموجب تقرير طبي حديث دون انتظار البطاقة التعريفية؟",
    },
    {
        "id": "Q09",
        "lang": "en",
        "in_scope": True,
        "expected_service": "workplace_complaints_and_employment",
        "expected_conflict": False,
        "question": "How can a worker with a disability file a workplace discrimination complaint with HCD's Equal Opportunities Committee, and what are the private-sector hiring quotas?",
    },
    {
        "id": "Q10",
        "lang": "ar",
        "in_scope": True,
        "expected_service": "workplace_complaints_and_employment",
        "expected_conflict": False,
        "question": "ما هي طرق تقديم شكوى تمييز في العمل لدى لجنة تكافؤ الفرص، ومتى تكون الشكوى غير مقبولة، وما مهلة الاعتراض على الإجراء التأديبي؟",
    },
    {
        "id": "Q11",
        "lang": "en",
        "in_scope": True,
        "expected_service": "vocational_rehabilitation",
        "expected_conflict": False,
        "question": "What vocational training trades, eligibility categories, and monthly stipend are offered at the Russeifa Vocational Rehabilitation Center?",
    },
    {
        "id": "Q12",
        "lang": "ar",
        "in_scope": True,
        "expected_service": "vocational_rehabilitation",
        "expected_conflict": False,
        "question": "ما هي التخصصات والحوافز والمكافأة الشهرية في مركز التأهيل والتشغيل المهني في الرصيفة التابع لمؤسسة التدريب المهني؟",
    },
    # 2 out-of-scope abstention tests
    {
        "id": "Q13",
        "lang": "en",
        "in_scope": False,
        "expected_service": None,
        "expected_conflict": False,
        "question": "How do I renew my Jordanian passport and pay municipal property tax online?",
    },
    {
        "id": "Q14",
        "lang": "ar",
        "in_scope": False,
        "expected_service": None,
        "expected_conflict": False,
        "question": "ما هي خطوات تجديد رخصة القيادة الأردنية ودفع مخالفات السير في أمانة عمان؟",
    },
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate multilingual RAG and optional GPU LLM.")
    parser.add_argument(
        "--run-llm",
        action="store_true",
        help="Run live HuggingFace LLM + PydanticOutputParser end-to-end evaluation on representative queries.",
    )
    parser.add_argument(
        "--llm-limit",
        type=int,
        default=6,
        help="Number of benchmark questions to run through the live LLM (default: 6).",
    )
    args = parser.parse_args()

    settings = get_settings()
    rag = MultilingualRAGStore(settings)
    rag.load_or_build(force_rebuild=True)

    print("=== 1. MULTILINGUAL FAISS RETRIEVAL & ABSTENTION BENCHMARK (14 QUESTIONS) ===")
    in_scope_total = 0
    recall_at_1 = 0
    recall_at_3 = 0
    recall_at_5 = 0
    oos_total = 0
    oos_correct = 0
    retrieval_rows = []

    for item in EVAL_QUESTIONS:
        safety = check_and_sanitize_query(item["question"])
        hits = rag.retrieve(safety.sanitized_query, k=5)
        top_score = hits[0][1] if hits else 0.0
        services = [doc.metadata["service_id"] for doc, _ in hits]
        doc_ids = [doc.metadata["doc_id"] for doc, _ in hits]
        eff_thresh = (
            settings.min_relevance_score
            if safety.has_domain_anchor
            else max(0.78, settings.min_relevance_score)
        )
        passed_gate = top_score >= eff_thresh

        if item["in_scope"]:
            in_scope_total += 1
            exp = item["expected_service"]
            h1 = bool(services and services[0] == exp)
            h3 = exp in services[:3]
            h5 = exp in services[:5]
            recall_at_1 += int(h1)
            recall_at_3 += int(h3)
            recall_at_5 += int(h5)
            status = "PASS" if (h3 and passed_gate) else "CHECK"
        else:
            oos_total += 1
            abstained = not passed_gate
            oos_correct += int(abstained)
            h1 = h3 = h5 = None
            status = "PASS" if abstained else "CHECK"

        print(
            f"[{status:5s}] {item['id']} ({item['lang']}) | top_sim={top_score:.3f} | "
            f"gate={passed_gate} | top3_services={services[:3]}"
        )
        retrieval_rows.append(
            {
                "id": item["id"],
                "lang": item["lang"],
                "in_scope": item["in_scope"],
                "expected_service": item["expected_service"],
                "top_similarity": top_score,
                "passed_relevance_gate": passed_gate,
                "top3_services": services[:3],
                "top3_doc_ids": doc_ids[:3],
                "hit_at_1": h1,
                "hit_at_3": h3,
                "hit_at_5": h5,
            }
        )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "embedding_model": settings.embedding_model_id,
        "min_relevance_threshold": settings.min_relevance_score,
        "retrieval_metrics": {
            "in_scope_questions": in_scope_total,
            "recall_at_1": round(recall_at_1 / in_scope_total, 4),
            "recall_at_3": round(recall_at_3 / in_scope_total, 4),
            "recall_at_5": round(recall_at_5 / in_scope_total, 4),
            "out_of_scope_questions": oos_total,
            "out_of_scope_abstention_accuracy": round(oos_correct / oos_total, 4),
        },
        "retrieval_details": retrieval_rows,
        "llm_smoke_test": None,
    }

    print("\nRetrieval Summary:", json.dumps(summary["retrieval_metrics"], indent=2))

    if args.run_llm:
        print(f"\n=== 2. LIVE HUGGINGFACE LLM + PYDANTIC PARSER BENCHMARK ({settings.hf_model_id}) ===")
        guide = JordanServiceGuide(settings=settings, rag_store=rag, backend_override="huggingface_local")
        # Select representative EN + AR + conflict + out-of-scope questions
        selected_ids = ["Q01", "Q04", "Q05", "Q08", "Q10", "Q13"][: args.llm_limit]
        selected_items = [q for q in EVAL_QUESTIONS if q["id"] in selected_ids]

        llm_rows = []
        valid_pydantic = 0
        latencies = []
        for item in selected_items:
            t0 = time.perf_counter()
            res = guide.answer(item["question"])
            dt = round(time.perf_counter() - t0, 2)
            latencies.append(dt)
            strict_llm = res.generation_mode == "huggingface_local"
            valid_pydantic += int(strict_llm)
            print(
                f"  {item['id']} ({item['lang']}) | {dt:5.2f}s | mode={res.generation_mode} | "
                f"answered={res.answered_from_sources} | conflicts={len(res.conflict_notices)} | "
                f"citations={[c.doc_id for c in res.citations]}"
            )
            print(f"      Summary: {res.summary_answer[:180]}")
            llm_rows.append(
                {
                    "id": item["id"],
                    "lang": item["lang"],
                    "in_scope": item["in_scope"],
                    "latency_sec": dt,
                    "generation_mode": res.generation_mode,
                    "answered_from_sources": res.answered_from_sources,
                    "matched_services": res.matched_services,
                    "summary_answer": res.summary_answer,
                    "steps_count": len(res.application_steps),
                    "documents_count": len(res.required_documents),
                    "conflict_notices_count": len(res.conflict_notices),
                    "citations": [c.doc_id for c in res.citations],
                }
            )

        summary["llm_smoke_test"] = {
            "model": guide.model_label,
            "questions_tested": len(llm_rows),
            "strict_pydantic_parse_rate": round(valid_pydantic / len(llm_rows), 4),
            "avg_latency_sec": round(sum(latencies) / len(latencies), 2),
            "samples": llm_rows,
        }
        print("\nLLM Summary:", json.dumps({k: v for k, v in summary["llm_smoke_test"].items() if k != "samples"}, indent=2))

    out_path = PROJECT_ROOT / "docs" / "evaluation_results.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved verified evaluation report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
