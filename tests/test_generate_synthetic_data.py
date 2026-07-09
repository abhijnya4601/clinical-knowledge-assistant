import sqlite3

from src.sql_source.generate_synthetic_data import generate


def test_generate_creates_expected_row_counts(tmp_path):
    db_path = tmp_path / "test_clinical.db"
    generate(db_path=db_path, num_patients=20)

    conn = sqlite3.connect(db_path)
    (patient_count,) = conn.execute("SELECT COUNT(*) FROM patients").fetchone()
    assert patient_count == 20

    (distinct_ids,) = conn.execute("SELECT COUNT(DISTINCT patient_id) FROM patients").fetchone()
    assert distinct_ids == 20
    conn.close()


def test_generate_is_reproducible_with_fixed_seed(tmp_path):
    db_path_a = tmp_path / "a.db"
    db_path_b = tmp_path / "b.db"
    generate(db_path=db_path_a, num_patients=10)
    generate(db_path=db_path_b, num_patients=10)

    conn_a, conn_b = sqlite3.connect(db_path_a), sqlite3.connect(db_path_b)
    names_a = conn_a.execute("SELECT first_name, last_name FROM patients ORDER BY patient_id").fetchall()
    names_b = conn_b.execute("SELECT first_name, last_name FROM patients ORDER BY patient_id").fetchall()
    assert names_a == names_b
    conn_a.close()
    conn_b.close()
