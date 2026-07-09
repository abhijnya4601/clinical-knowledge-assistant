import pytest

from src.sql_source.query_tool import UnsafeSqlError, _extract_sql, _validate_sql


def test_validate_accepts_plain_select():
    _validate_sql("SELECT * FROM patients WHERE patient_id = 'P00001'")


def test_validate_accepts_join():
    _validate_sql("SELECT m.drug_name FROM medications m JOIN patients p ON m.patient_id = p.patient_id")


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE patients",
        "DELETE FROM patients",
        "UPDATE patients SET first_name = 'x'",
        "SELECT * FROM patients; DROP TABLE patients",
        "SELECT * FROM secret_table",
        "PRAGMA table_info(patients)",
    ],
)
def test_validate_rejects_unsafe_sql(sql):
    with pytest.raises(UnsafeSqlError):
        _validate_sql(sql)


def test_extract_sql_strips_markdown_fences():
    raw = "```sql\nSELECT * FROM patients\n```"
    assert _extract_sql(raw) == "SELECT * FROM patients"


def test_extract_sql_strips_single_backticks():
    raw = "`SELECT * FROM patients`"
    assert _extract_sql(raw) == "SELECT * FROM patients"
