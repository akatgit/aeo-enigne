# Getting started

Dependency installation, running the app, and how to ingest data and confirm
it worked. For architecture/design background, see `README.md`,
`docs/UI_DESIGN_SPEC.md`, and `docs/AEO_Content_Enrichment_Engine_v2.pdf`.

## Prerequisites

| Tool | Version | Notes |
|---|---|---|
| Python | 3.11+ | developed against 3.14 |
| Node.js | 18+ | developed against 24; ships npm |
| PostgreSQL | 14+ with `pgvector` | only if you want the production DB path — see [Database](#4-database) |

An LLM API key (OpenAI or Anthropic) is **optional**. Every skill's
deterministic layer produces complete output without one — the pipeline
degrades gracefully, leaving only LLM-authored fields (description prose,
sizing guidance text, comfort score, aesthetic tags) empty rather than
failing. See `demo.py` for a script that makes this split visible.

## 1. Backend dependencies

```bash
pip install -r requirements.txt
```

This installs FastAPI, SQLAlchemy, `psycopg2-binary` (Postgres driver),
ChromaDB, LangGraph, and the OpenAI/Anthropic SDKs. If you hit
`ModuleNotFoundError` for any of these later, re-run the command above —
it usually means a partial/stale environment rather than a missing
requirement.

## 2. Frontend dependencies

```bash
cd frontend
npm install
```

## 3. Configuration

```bash
cp .env.example .env
```

Then edit `.env`. The fields that matter most:

- **`DATABASE_URL`** — **defaults to PostgreSQL**
  (`postgresql://localhost:5432/aeo_engine`), and every command in
  [§4](#4-database)/[§5](#5-running-the-app) that touches the database will
  fail with `psycopg2.OperationalError: connection to server ... failed:
  Connection refused` until either a Postgres server is actually reachable
  at that URL, or you switch this line. For local dev with zero setup,
  replace it with the SQLite line already in `.env.example` (commented
  out): `DATABASE_URL=sqlite:///./data/aeo_engine.db`. Everything in this
  repo (API, `demo.py`, tests) works against either — this is the one
  setting that determines which.
- **`OPENAI_API_KEY`** / **`ANTHROPIC_API_KEY`** — optional (see
  Prerequisites above). Set `LLM_MODEL` to a `claude*` name to route to
  Anthropic; anything else routes to OpenAI.
- **`CHROMA_PERSIST_DIR`** — where the memory/preference store's ChromaDB
  data lives (default `./data/chroma_db`). Created automatically on first
  write, nothing to set up.

## 4. Database

**SQLite (recommended for local dev)** — requires `DATABASE_URL` in `.env`
to already be the `sqlite:///...` line from §3, not the Postgres default.
With that set, there's nothing to run manually: the API server creates
every table on startup if they don't already exist (`api/main.py`'s
lifespan hook calls `db.init_db()`, which is idempotent — safe to run
against a database that already has some of the tables from an earlier
version). To create them ahead of time instead:

```bash
python -c "import db; db.init_db()"
```

**PostgreSQL (production-shaped)**:

```bash
psql -U postgres -c "CREATE DATABASE aeo_engine;"
psql -U postgres -d aeo_engine -f db/init_db.sql
```

`db/init_db.sql` is the schema of record — it also creates the `pgvector`
extension and the `preferences` table's `ivfflat` index, which the
SQLAlchemy models (`db/models.py`) can't express. Run it directly at least
once on Postgres rather than relying on the app's own `init_db()` for that
table.

## 5. Running the app

Two servers, in separate terminals:

```bash
# Terminal 1 — API (port 8000)
uvicorn api.main:app --reload --port 8000

# Terminal 2 — frontend (port 5173)
cd frontend
npm run dev
```

Open **http://localhost:5173** — it redirects to the Ingestion Console
(`/ingest`). The dev server proxies `/api/*` to `localhost:8000`
(`frontend/vite.config.ts`), so no CORS configuration is needed locally.

**Or, one command that does all of the above and seeds sample data:**

```bash
python demo.py            # runs 3 sample products, prints a skill-vs-LLM
                           # report, starts both servers if not already
                           # running, and opens the Workbench in a browser
python demo.py --no-ui    # same report, skips launching servers/browser
```

## 6. Ingesting data

**A — Single product, via the UI**
1. Go to `/ingest` → "Single product" tab (default).
2. Click **Quick sync** to load a ready-made sample (TrailCo Alpine
   Jacket), or fill in Product ID, Brand, and the four content fields
   yourself (HTML meta tags, design copy, product description, review
   feed).
3. Click **Generate semantic blueprint**.
4. It auto-navigates to `/workbench/:runId` once the pipeline finishes
   (a couple seconds with no LLM key configured; ~15–30s with one, per the
   in-UI hint).

**B — Batch, via the UI**
1. Go to `/ingest` → "Batch upload" tab.
2. Click **Load sample batch** (3 products), or paste/upload a JSON array
   of products — same fields as single-product ingestion: `product_id`,
   `brand`, `category`, `raw_seo_meta`, `raw_reviews`, `raw_design_copy`,
   `raw_product_description`.
3. Click **Upload batch**. The table below updates live as each product
   finishes, with its status and skill-time-vs-LLM-time split.

**C — Directly via the API** (scripting/automation)

```bash
curl -X POST http://localhost:8000/api/batch \
  -H "Content-Type: application/json" \
  -d '{"products": [{"product_id": "TEST-001", "brand": "TrailCo", "raw_product_description": "A waterproof hiking jacket."}]}'
# -> {"batch_id": "...", "status": "processing", "total_products": 1}

curl http://localhost:8000/api/batch/<batch_id>   # poll until status = "completed"
```

**D — Ready-made fixture data**, if you want more than the built-in
samples: `data/test_data_exhaustive.json` has 10 products (`TEST-001`
through `TEST-010`) covering the happy path, guardrail triggers, PII,
sparse/empty inputs, contradictory reviews, and high review volume, plus
`data/sample_products.json`'s 3 realistic TrailCo products.

## 7. Validating it worked

- **Workbench** (`/workbench/:runId`) — the generated JSON-LD with syntax
  highlighting, semantic gaps, review insights (each metric labeled
  code-extracted vs AI-generated), and aesthetic tags. **Export JSON-LD**
  downloads the schema for inspection.
- **Analytics** (`/analytics`) — the aggregate view across everything
  you've ingested so far: total products enriched, guardrail pass/fail
  rate, most common gap types, code-caught vs LLM-caught violations,
  skill-vs-LLM processing time, and memory corrections over time. If this
  page shows non-zero numbers, ingestion → persistence → aggregation is
  working end to end.
- **API directly**:
  - `GET /api/run/{run_id}` — full detail for one run
  - `GET /api/batch/{batch_id}` — a batch's items and status
  - `GET /api/analytics` — the aggregate stats above, as JSON
- **Automated tests**:
  ```bash
  pytest -q            # everything
  pytest -m skill      # skill-layer only — no LLM, no network, <5s
  pytest -m e2e        # full-pipeline tests through the real graph
  ```
- **Database, directly** (SQLite — the `sqlite3` CLI isn't installed on
  Windows by default, so this uses Python's built-in `sqlite3` module
  instead):
  ```bash
  python -c "
  import sqlite3
  con = sqlite3.connect('data/aeo_engine.db')
  query = '''select p.product_id, r.status, r.guardrail_status
             from products p join enrichment_runs r on r.product_id = p.id'''
  for row in con.execute(query):
      print(row)
  "
  ```

## Troubleshooting

- **`psycopg2.OperationalError: connection to server ... failed: Connection
  refused`** from `db.init_db()`, `uvicorn api.main:app`, or `demo.py` —
  `DATABASE_URL` in `.env` is still the PostgreSQL default and no Postgres
  server is reachable at that address. Either start one, or switch
  `DATABASE_URL` to the SQLite line (§3) — this is by far the most common
  first error. (`pytest` is unaffected either way — its database-touching
  tests point themselves at an isolated, temporary SQLite file regardless
  of `.env`.)

- **`no such table: ...` on an existing SQLite file** — the API server's
  startup hook creates any missing tables automatically; just restart it
  (or run `python -c "import db; db.init_db()"` manually). If the error
  persists, the file may predate a schema change in a way `init_db()`
  can't reconcile (it only adds missing tables, it doesn't alter existing
  ones) — delete the stale `data/*.db` file and restart.
- **A batch/run's timestamps look wrong** — should read correctly as of
  this version (`db/repository.py`'s `_iso()` helper). If you see a
  multi-hour offset again, it's almost certainly a naive (no UTC suffix)
  timestamp reaching the frontend — check `.isoformat()` call sites.
- **ChromaDB errors from short-lived `python -c` scripts** — creating many
  `chromadb.PersistentClient` instances back-to-back within one throwaway
  process can trip an internal ChromaDB client-registry issue. It doesn't
  happen through normal usage (pytest, `uvicorn`, the app) since those
  don't repeatedly tear down and recreate the client; `retrieve_preferences`
  and `get_correction_counts_by_date` also degrade to an empty result
  rather than crashing if it does occur.
- **Frontend dev server still "running" after you thought you stopped
  it (Windows)** — `npm run dev` spawns a child `vite` process that
  doesn't always die with the parent. Check for orphaned `node.exe`
  processes if port 5173 stays busy after stopping it.
