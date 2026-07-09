# Multi-Source Clinical Knowledge Assistant

A RAG system that answers clinical questions by routing across three differently-shaped
sources -- unstructured guideline documents, a structured patient/claims database, and a
drug-interaction reference table -- rather than treating RAG as a single vector-search hop.

**No real patient data anywhere in this repo.** The "patient/claims database" is entirely
Faker-generated (fixed seed, see `src/sql_source/generate_synthetic_data.py`), and the drug
interaction table is a small illustrative reference set, not a licensed RxNorm export. Any
guideline PDFs you ingest should be public documents (CDC/WHO guidance, drug label PDFs,
etc.) that you supply yourself in `data/pdfs/`.

## Architecture

```
question --> router (Ollama) --> one or more of:
                                    - guidelines   (Chroma vector search over chunked PDFs)
                                    - patient_db   (NL -> validated read-only SQL over SQLite)
                                    - drug_reference (exact-match lookup over a CSV table)
                                  --> evidence blocks with citation tags
                                  --> synthesis (Ollama) --> cited answer
```

The routing step is a lightweight classifier (`src/routing/router.py`), not a full agent
framework -- but it's a real "decide which tool(s) to use" step, with a keyword-based
fallback if the LLM call fails or returns malformed output.

The pipeline (`src/agent/pipeline.py`) adds one agentic behavior beyond single-shot
retrieve-then-generate: if the first guideline vector search returns a weak match (or
nothing), it asks the LLM to reformulate the query (expand abbreviations/synonyms) and
retries retrieval once before giving up.

Stack: 100% local and free -- Ollama for routing/synthesis, `sentence-transformers`
(HuggingFace, local) for embeddings, Chroma for vector search, SQLite for the synthetic
structured source.

## Project layout

```
src/
  config.py              paths, model names, chunk sizes -- single source of truth
  ingestion/              PDF loading, paragraph-aware chunking, embeddings
  vectorstore/            Chroma wrapper (upsert + query)
  sql_source/             schema, synthetic data generator, safe NL->SQL query tool
  reference_source/       synthetic drug-interaction CSV + lookup
  routing/                LLM-based source router with keyword fallback
  synthesis/              builds evidence blocks + generates a cited answer
  agent/pipeline.py       orchestrates route -> retrieve -> (reformulate+retry) -> synthesize
  eval/                   test set, metrics, eval harness
scripts/                  one-off setup scripts (build DB, ingest PDFs)
tests/                    offline-testable unit tests (no Ollama required)
main.py                   CLI: ask a single question end-to-end
```

## Setup

1. Install [Ollama](https://ollama.com) and pull a model:
   ```
   ollama pull llama3.2:3b   # fast, good for local dev
   # or: ollama pull llama3.1:8b   # slower, noticeably better instruction-following
   ollama serve
   ```
2. Python environment (3.11 or 3.12 -- 3.14 breaks the `tokenizers` wheel build as of
   this writing):
   ```
   python3.12 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   cp .env.example .env   # adjust OLLAMA_MODEL if you pulled a different one
   ```
3. Build the synthetic SQL database:
   ```
   .venv/bin/python -m scripts.build_sql_db
   ```
4. Add clinical guideline PDFs to `data/pdfs/`, then ingest them:
   ```
   .venv/bin/python -m scripts.ingest_pdfs --reset
   ```

## Usage

```
.venv/bin/python main.py "What lifestyle changes are recommended for managing hypertension?"
.venv/bin/python main.py "Is there a known interaction between Warfarin and Ibuprofen?"
.venv/bin/python main.py "How many claims does patient P00001 have on file?"
```

## Evaluation harness

```
.venv/bin/python -m src.eval.run_eval
```

Runs the question set in `src/eval/test_set.json` through the full pipeline and reports:
routing accuracy, retrieval precision/recall (once you fill in real `relevant_chunk_ids`
after ingesting your chosen PDFs), citation coverage, an LLM-as-judge hallucination rate,
and latency (avg/p95). Full per-case results are written to `data/eval_runs/`.

## Tests

```
.venv/bin/python -m pytest
```

All 28 tests run offline (no Ollama or model download needed) -- they cover chunking,
the drug-interaction lookup, SQL-safety validation, the router's keyword fallback, and
the eval metrics themselves.

## Known limitations

- **NL-to-SQL is a single LLM call with a safety net, not a robust text-to-SQL system.**
  It's restricted to read-only `SELECT`s against an explicit table allowlist (see
  `src/sql_source/query_tool.py`), so a bad query fails closed (no results) rather than
  executing something unsafe -- but with a small model (e.g. `llama3.2:3b`), compound
  questions that need patient_db *and* drug_reference together (e.g. "does this patient's
  medication list have any interactions?") can trip up the SQL generation step. A larger
  model (`llama3.1:8b`+) or a two-step "first fetch this patient's medications, then check
  interactions" rewrite would make this more reliable.
- **The weak-match distance threshold for the reformulate-and-retry hop is a heuristic**
  (`WEAK_MATCH_DISTANCE_THRESHOLD` in `src/agent/pipeline.py`) tuned by eyeballing a couple
  of examples, not calibrated against the eval set yet.
- The starter `test_set.json` has placeholder (empty) `relevant_chunk_ids` -- retrieval
  precision/recall are only meaningful once you've ingested real PDFs and filled those in.
