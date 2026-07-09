import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
CHROMA_DIR = DATA_DIR / "chroma"
SQL_DB_PATH = DATA_DIR / "sql" / "clinical.db"
REFERENCE_CSV_PATH = ROOT_DIR / "src" / "reference_source" / "data" / "drug_interactions.csv"
EVAL_RUNS_DIR = DATA_DIR / "eval_runs"

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

CHROMA_COLLECTION_NAME = "clinical_guidelines"
CHUNK_SIZE_CHARS = 1200
CHUNK_OVERLAP_CHARS = 200
TOP_K_RETRIEVAL = 5
