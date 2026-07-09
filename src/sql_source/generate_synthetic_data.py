"""Generate a small synthetic patient/claims SQLite database using Faker.

Every row is fabricated (fixed seed for reproducibility) -- there is no real
patient data anywhere in this project, which is required since this repo is
public on GitHub.

Drug names deliberately overlap with src/reference_source/data/drug_interactions.csv
so that a query like "does this patient have an interaction risk?" requires
joining the SQL source with the reference lookup source -- a good test case
for the routing layer.
"""

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

from src.config import SQL_DB_PATH

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

SEED = 42
NUM_PATIENTS = 150

CONDITIONS = [
    ("I10", "Essential (primary) hypertension"),
    ("E11.9", "Type 2 diabetes mellitus without complications"),
    ("J45.909", "Unspecified asthma, uncomplicated"),
    ("E78.5", "Hyperlipidemia, unspecified"),
    ("F32.9", "Major depressive disorder, single episode, unspecified"),
    ("M54.5", "Low back pain"),
    ("J06.9", "Acute upper respiratory infection, unspecified"),
    ("N39.0", "Urinary tract infection, site not specified"),
]

# (drug_name, rxnorm_code) -- codes are illustrative, not guaranteed real RxCUIs.
MEDICATIONS = [
    ("Metformin", "6809"),
    ("Lisinopril", "29046"),
    ("Atorvastatin", "83367"),
    ("Warfarin", "11289"),
    ("Amoxicillin", "723"),
    ("Ibuprofen", "5640"),
    ("Sertraline", "36437"),
    ("Omeprazole", "7646"),
    ("Albuterol", "435"),
    ("Insulin glargine", "274783"),
]

PROCEDURES = [
    ("99213", "Office visit, established patient, low complexity"),
    ("99214", "Office visit, established patient, moderate complexity"),
    ("80053", "Comprehensive metabolic panel"),
    ("85025", "Complete blood count with differential"),
    ("93000", "Electrocardiogram, routine"),
    ("71046", "Chest X-ray, 2 views"),
]

CLAIM_STATUSES = ["paid", "pending", "denied"]


def _random_date(fake: Faker, start_years_ago: int, end_years_ago: int = 0) -> date:
    start = date.today() - timedelta(days=365 * start_years_ago)
    end = date.today() - timedelta(days=365 * end_years_ago)
    return fake.date_between(start_date=start, end_date=end)


def generate(db_path=SQL_DB_PATH, num_patients: int = NUM_PATIENTS) -> None:
    random.seed(SEED)
    fake = Faker()
    Faker.seed(SEED)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA_PATH.read_text())
    conn.executescript(
        "DELETE FROM claims; DELETE FROM medications; DELETE FROM conditions; DELETE FROM patients;"
    )

    for p in range(num_patients):
        patient_id = f"P{p:05d}"
        dob = fake.date_of_birth(minimum_age=1, maximum_age=90)
        conn.execute(
            "INSERT INTO patients VALUES (?, ?, ?, ?, ?, ?)",
            (
                patient_id,
                fake.first_name(),
                fake.last_name(),
                dob.isoformat(),
                random.choice(["F", "M"]),
                fake.state_abbr(),
            ),
        )

        for c in range(random.randint(0, 3)):
            icd10, desc = random.choice(CONDITIONS)
            conn.execute(
                "INSERT INTO conditions VALUES (?, ?, ?, ?, ?)",
                (f"{patient_id}-COND{c}", patient_id, icd10, desc, _random_date(fake, 5).isoformat()),
            )

        for m in range(random.randint(0, 3)):
            drug, rxnorm = random.choice(MEDICATIONS)
            start = _random_date(fake, 3)
            end = None if random.random() < 0.6 else (start + timedelta(days=random.randint(30, 400)))
            conn.execute(
                "INSERT INTO medications VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    f"{patient_id}-MED{m}",
                    patient_id,
                    drug,
                    rxnorm,
                    start.isoformat(),
                    end.isoformat() if end else None,
                    random.choice(["10mg daily", "20mg twice daily", "500mg twice daily", "1 tablet at bedtime"]),
                ),
            )

        for cl in range(random.randint(0, 4)):
            proc_code, proc_desc = random.choice(PROCEDURES)
            conn.execute(
                "INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    f"{patient_id}-CLAIM{cl}",
                    patient_id,
                    _random_date(fake, 2).isoformat(),
                    proc_code,
                    proc_desc,
                    round(random.uniform(50, 2500), 2),
                    random.choice(CLAIM_STATUSES),
                ),
            )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    generate()
    print(f"Synthetic database written to {SQL_DB_PATH}")
