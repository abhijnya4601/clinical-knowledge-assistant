-- Synthetic patient/claims database. No real PHI: every row is Faker-generated.

CREATE TABLE IF NOT EXISTS patients (
    patient_id   TEXT PRIMARY KEY,
    first_name   TEXT NOT NULL,
    last_name    TEXT NOT NULL,
    dob          TEXT NOT NULL,
    sex          TEXT NOT NULL,
    state        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conditions (
    condition_id    TEXT PRIMARY KEY,
    patient_id      TEXT NOT NULL REFERENCES patients(patient_id),
    icd10_code      TEXT NOT NULL,
    description     TEXT NOT NULL,
    diagnosed_date  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS medications (
    medication_id  TEXT PRIMARY KEY,
    patient_id     TEXT NOT NULL REFERENCES patients(patient_id),
    drug_name      TEXT NOT NULL,
    rxnorm_code    TEXT NOT NULL,
    start_date     TEXT NOT NULL,
    end_date       TEXT,
    dose           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    claim_id        TEXT PRIMARY KEY,
    patient_id      TEXT NOT NULL REFERENCES patients(patient_id),
    claim_date      TEXT NOT NULL,
    procedure_code  TEXT NOT NULL,
    description     TEXT NOT NULL,
    amount          REAL NOT NULL,
    status          TEXT NOT NULL
);
