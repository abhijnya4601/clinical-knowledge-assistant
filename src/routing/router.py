"""Decide which source(s) a query needs: guideline vector store, patient/claims SQL DB,
and/or the drug-interaction reference lookup. This is the "agentic routing" layer --
deliberately a lightweight classifier, not a full agent framework.

Ollama does the classification. If Ollama is unreachable (e.g. running the eval
harness without the server up), a keyword heuristic is used as a fallback so the
rest of the pipeline stays testable offline.
"""

import json
import re
from dataclasses import dataclass, field

import ollama

from src.config import OLLAMA_HOST, OLLAMA_MODEL

VALID_SOURCES = {"guidelines", "patient_db", "drug_reference"}

ROUTER_SYSTEM_PROMPT = """You route a clinical question to one or more data sources. Respond with ONLY a JSON object.

Sources:
- "guidelines": unstructured clinical guideline documents (e.g. general medical recommendations, disease management, screening advice).
- "patient_db": a structured SQL database of synthetic patient records, conditions, medications, and insurance claims. Use this for questions about specific patients, their history, medications, or claims.
- "drug_reference": a lookup table of known drug-drug interactions. Use this when the question asks whether two or more named drugs interact.

A question may need more than one source (e.g. "does this patient's medication list contain an interaction?" needs both patient_db and drug_reference).

Respond with JSON: {"sources": [...], "reasoning": "..."}
"""

_KEYWORD_RULES = [
    (re.compile(r"\binteract|interaction\b", re.I), "drug_reference"),
    (re.compile(r"\bpatient\b|\bclaim\b|\bmedication list\b|\bP\d{5}\b", re.I), "patient_db"),
]


@dataclass
class RoutingDecision:
    sources: list[str]
    reasoning: str = ""
    used_fallback: bool = False


def _heuristic_route(question: str) -> RoutingDecision:
    sources = {source for pattern, source in _KEYWORD_RULES if pattern.search(question)}
    if not sources:
        sources = {"guidelines"}
    return RoutingDecision(sources=sorted(sources), reasoning="keyword fallback", used_fallback=True)


def route(question: str) -> RoutingDecision:
    try:
        client = ollama.Client(host=OLLAMA_HOST)
        response = client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            format="json",
        )
        parsed = json.loads(response["message"]["content"])
        sources = [s for s in parsed.get("sources", []) if s in VALID_SOURCES]
        if not sources:
            return _heuristic_route(question)
        return RoutingDecision(sources=sources, reasoning=parsed.get("reasoning", ""))
    except Exception:
        return _heuristic_route(question)
