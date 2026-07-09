"""Metrics for the evaluation harness: retrieval precision/recall, routing accuracy,
citation coverage, and an LLM-as-judge hallucination check.
"""

import json
import re
from dataclasses import dataclass

import ollama

from src.config import OLLAMA_HOST, OLLAMA_MODEL


def retrieval_precision_recall(retrieved_ids: list[str], relevant_ids: list[str]) -> dict:
    retrieved_set, relevant_set = set(retrieved_ids), set(relevant_ids)
    if not retrieved_set and not relevant_set:
        return {"precision": 1.0, "recall": 1.0}
    if not relevant_set:
        return {"precision": 0.0 if retrieved_set else 1.0, "recall": 1.0}

    true_positives = len(retrieved_set & relevant_set)
    precision = true_positives / len(retrieved_set) if retrieved_set else 0.0
    recall = true_positives / len(relevant_set)
    return {"precision": precision, "recall": recall}


def routing_accuracy(predicted_sources: list[str], expected_sources: list[str]) -> float:
    predicted_set, expected_set = set(predicted_sources), set(expected_sources)
    if not expected_set:
        return 1.0 if not predicted_set else 0.0
    return len(predicted_set & expected_set) / len(expected_set | predicted_set)


def citation_coverage(answer_text: str) -> float:
    """Fraction of sentences in the answer that carry at least one citation tag
    like [guidelines:1]. A cheap, fast proxy for groundedness -- not a substitute
    for the LLM-judge hallucination check below, but useful for quick regression
    tracking since it doesn't need a model call.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer_text) if s.strip()]
    if not sentences:
        return 0.0
    cited = sum(1 for s in sentences if re.search(r"\[(guidelines|patient_db|drug_reference):\d+\]", s))
    return cited / len(sentences)


def must_mention_score(answer_text: str, must_mention: list[str]) -> float:
    if not must_mention:
        return 1.0
    answer_lower = answer_text.lower()
    hits = sum(1 for term in must_mention if term.lower() in answer_lower)
    return hits / len(must_mention)


@dataclass
class HallucinationVerdict:
    hallucinated: bool
    explanation: str


HALLUCINATION_JUDGE_PROMPT = """You are a strict fact-checker. Given the EVIDENCE and the ANSWER below,
determine whether the ANSWER makes any factual claim that is NOT supported by the EVIDENCE.

Respond with ONLY a JSON object: {"hallucinated": true|false, "explanation": "..."}
"""


def llm_judge_hallucination(evidence_text: str, answer_text: str) -> HallucinationVerdict:
    client = ollama.Client(host=OLLAMA_HOST)
    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": HALLUCINATION_JUDGE_PROMPT},
            {"role": "user", "content": f"EVIDENCE:\n{evidence_text}\n\nANSWER:\n{answer_text}"},
        ],
        format="json",
    )
    parsed = json.loads(response["message"]["content"])
    return HallucinationVerdict(
        hallucinated=bool(parsed.get("hallucinated", False)),
        explanation=parsed.get("explanation", ""),
    )
