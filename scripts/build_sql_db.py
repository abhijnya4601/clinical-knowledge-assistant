"""Build the synthetic patient/claims SQLite database.

Usage: python -m scripts.build_sql_db
"""

from src.sql_source.generate_synthetic_data import generate

if __name__ == "__main__":
    generate()
