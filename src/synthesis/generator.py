"""Synthesize a final, cited answer from retrieved evidence across one or more sources."""

from dataclasses import dataclass

import ollama

from src.config import OLLAMA_HOST, OLLAMA_MODEL

SYNTHESIS_SYSTEM_PROMPT = """You are a clinical knowledge assistant. Answer the user's question using ONLY
the evidence blocks provided below. Each evidence block has a citation tag like [guidelines:1], [patient_db:1],
or [drug_reference:1].

Rules:
- Every factual claim in your answer must end with the citation tag(s) that support it.
- If the evidence does not support an answer, say so explicitly -- do not guess or use outside knowledge.
- Be concise and clinically precise.
"""


@dataclass
class EvidenceBlock:
    tag: str  # e.g. "guidelines:1"
    source: str  # "guidelines" | "patient_db" | "drug_reference"
    content: str
    citation_detail: str  # human-readable, e.g. "cdc_hypertension.pdf p.4"


def build_evidence_blocks(vector_hits: list[dict], sql_rows: list[dict], interaction_hits: list) -> list[EvidenceBlock]:
    blocks: list[EvidenceBlock] = []

    for i, hit in enumerate(vector_hits, start=1):
        tag = f"guidelines:{i}"
        blocks.append(
            EvidenceBlock(
                tag=tag,
                source="guidelines",
                content=hit["text"],
                citation_detail=f"{hit['source_file']} p.{hit['page_number']}",
            )
        )

    if sql_rows:
        tag = "patient_db:1"
        blocks.append(
            EvidenceBlock(
                tag=tag,
                source="patient_db",
                content="\n".join(str(row) for row in sql_rows),
                citation_detail="synthetic patient/claims database query result",
            )
        )

    for i, hit in enumerate(interaction_hits, start=1):
        tag = f"drug_reference:{i}"
        blocks.append(
            EvidenceBlock(
                tag=tag,
                source="drug_reference",
                content=(
                    f"{hit.drug_a} + {hit.drug_b}: severity={hit.severity}, "
                    f"mechanism={hit.mechanism}, recommendation={hit.recommendation}"
                ),
                citation_detail="drug interaction reference table",
            )
        )

    return blocks


def _format_context(blocks: list[EvidenceBlock]) -> str:
    return "\n\n".join(f"[{b.tag}] ({b.citation_detail})\n{b.content}" for b in blocks)


@dataclass
class SynthesisResult:
    answer: str
    evidence_blocks: list[EvidenceBlock]
    grounded: bool  # False if there was no evidence to ground the answer in at all


def synthesize(question: str, blocks: list[EvidenceBlock]) -> SynthesisResult:
    if not blocks:
        return SynthesisResult(
            answer="I could not find supporting evidence in any connected source to answer this question.",
            evidence_blocks=[],
            grounded=False,
        )

    context = _format_context(blocks)
    client = ollama.Client(host=OLLAMA_HOST)
    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
            {"role": "user", "content": f"Evidence:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return SynthesisResult(answer=response["message"]["content"], evidence_blocks=blocks, grounded=True)
