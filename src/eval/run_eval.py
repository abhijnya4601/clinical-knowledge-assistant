"""Run the test set end-to-end through the pipeline and report retrieval precision/recall,
routing accuracy, citation coverage, hallucination rate, and latency.

Usage: python -m src.eval.run_eval
"""

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from src.agent.pipeline import answer_question
from src.config import EVAL_RUNS_DIR
from src.eval.metrics import (
    citation_coverage,
    llm_judge_hallucination,
    must_mention_score,
    retrieval_precision_recall,
    routing_accuracy,
)

TEST_SET_PATH = Path(__file__).resolve().parent / "test_set.json"


def load_test_set() -> list[dict]:
    data = json.loads(TEST_SET_PATH.read_text())
    return data["cases"]


def evaluate_case(case: dict) -> dict:
    result = answer_question(case["question"])
    retrieved_ids = [h["chunk_id"] for h in result.vector_hits]

    case_result = {
        "id": case["id"],
        "question": case["question"],
        "predicted_sources": result.routing.sources,
        "answer": result.synthesis.answer if result.synthesis else None,
        "latency_seconds": result.latency_seconds,
        "reformulated_query": result.reformulated_query,
        "routing_accuracy": routing_accuracy(result.routing.sources, case["expected_sources"]),
        "citation_coverage": citation_coverage(result.synthesis.answer) if result.synthesis else 0.0,
        "must_mention_score": must_mention_score(result.synthesis.answer if result.synthesis else "", case.get("must_mention", [])),
    }

    if case.get("relevant_chunk_ids"):
        case_result["retrieval"] = retrieval_precision_recall(retrieved_ids, case["relevant_chunk_ids"])
    else:
        case_result["retrieval"] = None

    try:
        evidence_text = "\n".join(b.content for b in result.synthesis.evidence_blocks) if result.synthesis else ""
        verdict = llm_judge_hallucination(evidence_text, case_result["answer"] or "")
        case_result["hallucinated"] = verdict.hallucinated
        case_result["hallucination_explanation"] = verdict.explanation
    except Exception as e:
        case_result["hallucinated"] = None
        case_result["hallucination_explanation"] = f"judge unavailable: {e}"

    return case_result


def summarize(case_results: list[dict]) -> dict:
    latencies = [c["latency_seconds"] for c in case_results]
    hallucination_flags = [c["hallucinated"] for c in case_results if c["hallucinated"] is not None]
    retrieval_precisions = [c["retrieval"]["precision"] for c in case_results if c["retrieval"]]
    retrieval_recalls = [c["retrieval"]["recall"] for c in case_results if c["retrieval"]]

    return {
        "num_cases": len(case_results),
        "avg_routing_accuracy": statistics.mean(c["routing_accuracy"] for c in case_results),
        "avg_citation_coverage": statistics.mean(c["citation_coverage"] for c in case_results),
        "avg_must_mention_score": statistics.mean(c["must_mention_score"] for c in case_results),
        "avg_retrieval_precision": statistics.mean(retrieval_precisions) if retrieval_precisions else None,
        "avg_retrieval_recall": statistics.mean(retrieval_recalls) if retrieval_recalls else None,
        "hallucination_rate": (sum(hallucination_flags) / len(hallucination_flags)) if hallucination_flags else None,
        "avg_latency_seconds": statistics.mean(latencies),
        "p95_latency_seconds": statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 2 else latencies[0],
    }


def main():
    cases = load_test_set()
    case_results = [evaluate_case(case) for case in cases]
    summary = summarize(case_results)

    EVAL_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_path = EVAL_RUNS_DIR / f"eval_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    run_path.write_text(json.dumps({"summary": summary, "cases": case_results}, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"\nFull report written to {run_path}")


if __name__ == "__main__":
    main()
