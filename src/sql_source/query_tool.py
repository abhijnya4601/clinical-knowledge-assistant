"""Natural-language -> SQL for the synthetic patient/claims database.

Ollama is given the schema and asked to write a single read-only query. Before
execution we enforce: SELECT-only, no semicolon-chained statements, and a table
allowlist -- this is a demo project, but "the LLM writes arbitrary SQL against
a database" is exactly the kind of thing that should never be trusted blindly.
"""

import re
import sqlite3
from dataclasses import dataclass

import ollama

from src.config import OLLAMA_HOST, OLLAMA_MODEL, SQL_DB_PATH

ALLOWED_TABLES = {"patients", "conditions", "medications", "claims"}

SCHEMA_DESCRIPTION = """
patients(patient_id, first_name, last_name, dob, sex, state)
conditions(condition_id, patient_id, icd10_code, description, diagnosed_date)
medications(medication_id, patient_id, drug_name, rxnorm_code, start_date, end_date, dose)
claims(claim_id, patient_id, claim_date, procedure_code, description, amount, status)
"""

SQL_SYSTEM_PROMPT = f"""You translate a natural-language question into a single SQLite SELECT query.

Schema:
{SCHEMA_DESCRIPTION}

Rules:
- Output ONLY the SQL query, no explanation, no markdown fences.
- Only use SELECT statements against the tables above.
- Never modify data (no INSERT/UPDATE/DELETE/DROP).
- Use table aliases and JOINs as needed for questions spanning multiple tables.
"""


@dataclass
class SqlQueryResult:
    question: str
    sql: str
    rows: list[dict]
    error: str | None = None


class UnsafeSqlError(ValueError):
    pass


def _extract_sql(raw_response: str) -> str:
    text = raw_response.strip()
    text = re.sub(r"^```sql\s*|^```\s*|```$", "", text, flags=re.MULTILINE).strip()
    text = text.strip("`").strip()
    return text


def _validate_sql(sql: str) -> None:
    normalized = sql.strip().rstrip(";").lower()
    if not normalized.startswith("select"):
        raise UnsafeSqlError("Only SELECT statements are allowed.")
    if ";" in sql.strip().rstrip(";"):
        raise UnsafeSqlError("Multiple statements are not allowed.")
    forbidden = ["insert", "update", "delete", "drop", "alter", "attach", "pragma"]
    if any(re.search(rf"\b{kw}\b", normalized) for kw in forbidden):
        raise UnsafeSqlError("Query contains a disallowed keyword.")

    referenced_tables = set(re.findall(r"\b(?:from|join)\s+([a-zA-Z_]+)", normalized))
    unknown = referenced_tables - ALLOWED_TABLES
    if unknown:
        raise UnsafeSqlError(f"Query references unknown table(s): {unknown}")


def nl_to_sql(question: str) -> str:
    client = ollama.Client(host=OLLAMA_HOST)
    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SQL_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
    )
    return _extract_sql(response["message"]["content"])


def run_sql(sql: str) -> list[dict]:
    _validate_sql(sql)
    conn = sqlite3.connect(SQL_DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(sql)
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


def answer_from_sql(question: str) -> SqlQueryResult:
    sql = nl_to_sql(question)
    try:
        rows = run_sql(sql)
        return SqlQueryResult(question=question, sql=sql, rows=rows)
    except (UnsafeSqlError, sqlite3.Error) as e:
        return SqlQueryResult(question=question, sql=sql, rows=[], error=str(e))
