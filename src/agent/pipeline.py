"""End-to-end orchestration: route -> retrieve (with an agentic reformulate-and-retry
hop for weak guideline retrieval) -> synthesize a cited answer.
"""

import time
from dataclasses import dataclass, field

import ollama

from src.config import OLLAMA_HOST, OLLAMA_MODEL
from src.reference_source import lookup as drug_lookup
from src.routing.router import RoutingDecision, route
from src.sql_source.query_tool import SqlQueryResult, answer_from_sql
from src.synthesis.generator import EvidenceBlock, SynthesisResult, build_evidence_blocks, synthesize
from src.vectorstore import chroma_store

# Chroma's default distance is a positive "smaller is better" score. This threshold
# is a heuristic starting point for all-MiniLM-L6-v2 style embeddings -- re-tune it
# against your own eval set (see src/eval) rather than trusting it blindly.
WEAK_MATCH_DISTANCE_THRESHOLD = 0.8

REFORMULATE_SYSTEM_PROMPT = """The following search query returned weak results against a clinical guideline
database. Rewrite it as a single, more retrievable search query: expand abbreviations, add likely medical
synonyms, and drop conversational phrasing. Respond with ONLY the rewritten query."""


@dataclass
class PipelineResult:
    question: str
    routing: RoutingDecision
    vector_hits: list[dict] = field(default_factory=list)
    sql_result: SqlQueryResult | None = None
    interaction_hits: list = field(default_factory=list)
    reformulated_query: str | None = None
    synthesis: SynthesisResult | None = None
    latency_seconds: float = 0.0


def _extract_drug_mentions(text: str) -> list[str]:
    text_lower = text.lower()
    return [d for d in drug_lookup.known_drug_names() if d.lower() in text_lower]


def _reformulate_query(question: str) -> str:
    client = ollama.Client(host=OLLAMA_HOST)
    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": REFORMULATE_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    return response["message"]["content"].strip()


def _retrieve_guidelines(question: str) -> tuple[list[dict], str | None]:
    hits = chroma_store.query(question)
    if hits and hits[0]["distance"] <= WEAK_MATCH_DISTANCE_THRESHOLD:
        return hits, None

    # Agentic second hop: the first retrieval was weak (or empty) -- reformulate and retry once.
    reformulated = _reformulate_query(question)
    retried_hits = chroma_store.query(reformulated)
    if retried_hits and (not hits or retried_hits[0]["distance"] < hits[0]["distance"]):
        return retried_hits, reformulated
    return hits, reformulated


def _resolve_drug_reference(question: str, sql_rows: list[dict]) -> list:
    mentioned = _extract_drug_mentions(question)
    candidate_drugs = set(mentioned)
    for row in sql_rows:
        if "drug_name" in row:
            candidate_drugs.add(row["drug_name"])

    candidates = sorted(candidate_drugs)
    hits = []
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            result = drug_lookup.check_interaction(candidates[i], candidates[j])
            if result:
                hits.append(result)
    return hits


def answer_question(question: str) -> PipelineResult:
    start = time.monotonic()
    routing = route(question)

    vector_hits: list[dict] = []
    reformulated_query = None
    sql_result: SqlQueryResult | None = None
    interaction_hits: list = []

    if "guidelines" in routing.sources:
        vector_hits, reformulated_query = _retrieve_guidelines(question)

    if "patient_db" in routing.sources:
        sql_result = answer_from_sql(question)

    if "drug_reference" in routing.sources:
        sql_rows = sql_result.rows if sql_result else []
        interaction_hits = _resolve_drug_reference(question, sql_rows)

    blocks: list[EvidenceBlock] = build_evidence_blocks(
        vector_hits=vector_hits,
        sql_rows=sql_result.rows if sql_result else [],
        interaction_hits=interaction_hits,
    )
    synthesis_result = synthesize(question, blocks)

    return PipelineResult(
        question=question,
        routing=routing,
        vector_hits=vector_hits,
        sql_result=sql_result,
        interaction_hits=interaction_hits,
        reformulated_query=reformulated_query,
        synthesis=synthesis_result,
        latency_seconds=time.monotonic() - start,
    )
