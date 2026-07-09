"""Simple in-memory lookup over the synthetic RxNorm-style drug interaction reference data.

This is deliberately not a vector search or a database -- it's a small structured
table, representative of the kind of exact-match reference/terminology lookups
(RxNorm, ICD-10, LOINC, ...) that real clinical systems rely on alongside RAG.
"""

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from src.config import REFERENCE_CSV_PATH


@dataclass
class InteractionResult:
    drug_a: str
    drug_b: str
    severity: str
    mechanism: str
    recommendation: str


@lru_cache(maxsize=1)
def _load() -> pd.DataFrame:
    df = pd.read_csv(REFERENCE_CSV_PATH)
    df["drug_a_lower"] = df["drug_a"].str.lower()
    df["drug_b_lower"] = df["drug_b"].str.lower()
    return df


def known_drug_names() -> list[str]:
    df = _load()
    return sorted(set(df["drug_a"]) | set(df["drug_b"]))


def check_interaction(drug_a: str, drug_b: str) -> InteractionResult | None:
    df = _load()
    a, b = drug_a.lower(), drug_b.lower()
    match = df[
        ((df["drug_a_lower"] == a) & (df["drug_b_lower"] == b))
        | ((df["drug_a_lower"] == b) & (df["drug_b_lower"] == a))
    ]
    if match.empty:
        return None
    row = match.iloc[0]
    return InteractionResult(
        drug_a=row["drug_a"],
        drug_b=row["drug_b"],
        severity=row["severity"],
        mechanism=row["mechanism"],
        recommendation=row["recommendation"],
    )


def interactions_for_drug(drug: str) -> list[InteractionResult]:
    df = _load()
    d = drug.lower()
    matches = df[(df["drug_a_lower"] == d) | (df["drug_b_lower"] == d)]
    return [
        InteractionResult(
            drug_a=row["drug_a"],
            drug_b=row["drug_b"],
            severity=row["severity"],
            mechanism=row["mechanism"],
            recommendation=row["recommendation"],
        )
        for _, row in matches.iterrows()
    ]
