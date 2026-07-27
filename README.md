# AEO Content Enrichment Engine

Enterprise platform for transforming fragmented e-commerce data into AI-readable JSON-LD schemas optimized for conversational search engines.

## Quick Start

```bash
cp .env.example .env                    # then edit DATABASE_URL — see below
pip install -r requirements.txt
cd frontend && npm install && cd ..

uvicorn api.main:app --reload --port 8000   # terminal 1
cd frontend && npm run dev                   # terminal 2 — http://localhost:5173
```

`DATABASE_URL` defaults to PostgreSQL; switch it to the SQLite line already
in `.env.example` for zero-setup local dev. The API server creates its own
tables on startup either way — no separate migration step needed for
SQLite. `python rag/load_corpus.py` loads the RAG corpus (brand taxonomy,
legal compliance matrix, seed schemas) into ChromaDB; optional for basic
use since every skill degrades gracefully without it.

**Full walkthrough** — dependency installation, running both servers,
ingesting data (single product, batch upload, or via the API), and how to
confirm it worked — is in **[`docs/GETTING_STARTED.md`](docs/GETTING_STARTED.md)**.
For a fast one-command tour: `python demo.py`.

## Project Structure

```
aeo-engine/
├── data/                        # Content assets (RAG corpus + test data)
│   ├── taxonomy/brand_taxonomy.json          # Brand vocabulary grounding
│   ├── compliance/legal_compliance_matrix.json  # 18 guardrail rules
│   ├── schemas/                 # 5 bootstrap JSON-LD examples
│   ├── sample_products.json     # 3 synthetic test products with reviews
│   └── test_data_exhaustive.json # 10 TEST-* products covering edge cases
├── skills/                      # preprocess()/build_llm_context()/postprocess() per node
├── prompts/                     # Prompt templates for all nodes
│   └── templates.py
├── graph/                       # LangGraph state + pipeline + node functions
│   ├── pipeline.py              # AEOState + graph construction
│   ├── nodes.py                 # node functions wiring skills together
│   └── timing.py                # skill-vs-LLM time instrumentation
├── guardrails/                  # Hybrid guardrail layer
│   ├── deterministic.py         # PII, denylist, legal, sentiment checks (Pass 1)
│   ├── llm_judge.py             # LLM brand safety evaluator (Pass 2)
│   └── self_correct.py          # code-first, then LLM, violation repair
├── memory/                      # Preference store + retrieval (ChromaDB)
│   └── preference_store.py
├── rag/                         # RAG corpus loading + retrieval
│   └── retriever.py
├── db/                          # Database schema + SQLAlchemy models/repository
│   ├── init_db.sql              # schema of record (run directly on PostgreSQL)
│   ├── models.py
│   └── repository.py
├── api/                         # FastAPI app — GET/POST endpoints the frontend calls
│   └── main.py
├── frontend/                    # React + TypeScript + Vite UI (Ingestion/Workbench/Analytics)
├── tests/                       # pytest suite — see docs/GETTING_STARTED.md §7
├── demo.py                      # one-command stakeholder demo + skill-vs-LLM report
├── docs/                        # Architecture + design + setup reference
│   ├── GETTING_STARTED.md       # install, run, ingest, validate
│   ├── UI_DESIGN_SPEC.md
│   └── AEO_Content_Enrichment_Engine_v2.pdf
├── SYSTEM_PROMPT.md             # Claude project system prompt
├── requirements.txt
├── .env.example
└── README.md
```

## Architecture Reference

See `docs/AEO_Content_Enrichment_Engine_v2.pdf` for the full architecture blueprint including node specifications, database schema, guardrail rules, and design rationale.
