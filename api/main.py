"""
AEO Content Enrichment Engine — FastAPI app.

API surface backing the React frontend (frontend/):
    - GET  /api/run/{run_id}                 — a single pipeline run (Workbench screen)
    - POST /api/approve/{run_id}             — human decision on a run (Control Room screen)
    - POST /api/run/{run_id}/suggest-fix     — on-demand AI fix suggestion for one
                                                violation (Control Room's "Fix with AI")
    - POST /api/rerun/{run_id}               — reject-with-feedback -> re-run the pipeline
                                                (Control Room's rejected-state "Re-run pipeline")
    - GET  /api/schema/{product_id}          — latest approved JSON-LD for a product
                                                (Control Room's approved-state "API Endpoint" delivery option)
    - GET  /api/products                     — one row per product, for History's Products List view
    - GET  /api/products/{product_id}/runs   — every run for one product, for History's Run Detail view
    - POST /api/batch             — kick off a multi-product pipeline run
    - GET  /api/batch/{batch_id}  — poll a batch's progress, including the
                                     per-product skill-time-vs-LLM-time split
                                     (Ingestion Console's Batch Upload tab)
    - GET  /api/analytics         — aggregate stats across every run/batch
                                     (Analytics screen)

Batch processing runs in a background task (FastAPI's BackgroundTasks,
Starlette's threadpool under the hood) rather than blocking the POST
request — a batch of any real size would otherwise hold the HTTP
connection open for as long as every product's LLM calls take combined.
The client polls GET /api/batch/{batch_id} for progress instead.

Run locally with: uvicorn api.main:app --reload --port 8000
"""
import copy
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from db import (
    create_batch,
    get_analytics,
    get_batch,
    get_latest_approved_schema,
    get_product_raw_inputs,
    get_products_list,
    get_run,
    get_run_history,
    init_db,
    save_approval,
    save_product,
    update_batch_item,
)
from graph import build_default_pipeline, build_initial_state
from graph.llm import call_llm, llm_call
from graph.timing import run_pipeline_with_timing
from guardrails import build_source_summary, get_at_path, load_brand_voice_context, set_at_path
from memory import get_correction_counts_by_date, retrieve_preferences, save_correction
from prompts.templates import SUGGEST_FIELD_FIX
from skills.schema_synthesis_skill import SchemaSynthesisSkill

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LEGAL_MATRIX_PATH = DATA_DIR / "legal_compliance_matrix.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Idempotent — create_all() only creates tables that don't exist yet,
    # so this is safe to run against an already-initialized database (a
    # dev SQLite file that predates a schema change, or production
    # PostgreSQL). On PostgreSQL, still run db/init_db.sql directly at
    # least once — it sets up the pgvector extension and ivfflat index
    # this ORM layer can't express (see db/models.py's init_db() docstring).
    init_db()
    yield


app = FastAPI(title="AEO Content Enrichment Engine API", lifespan=lifespan)

# Vite's default dev server origin — the only frontend that talks to this API today.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# Bound once against a throwaway instance — the method is pure (reads only
# its gap_type argument and a local dict), so there's no per-call state to
# re-create. Reusing schema_synthesis_skill.py's own mapping here (rather
# than hardcoding a second copy) means this can never drift from what
# Schema Synthesis actually writes to additionalProperty.
_gap_type_to_property = SchemaSynthesisSkill()._gap_type_to_property


def _annotate_gaps_with_filled_status(run: dict) -> dict:
    """Cross-reference each semantic gap against generated_schema.jsonld's
    additionalProperty array so the Workbench screen (Screen 2) can tell a
    gap Schema Synthesis already filled apart from one still needing
    attention, without re-parsing the JSON-LD client-side. A gap is
    "filled" only if BOTH its mapped property name shows up in
    additionalProperty AND it actually has a suggested_fill — a gap_type
    with no property mapping (e.g. weather_suitability) can never be
    "filled" this way, matching schema_synthesis_skill.py's own gap-filling
    logic (only the 5 mapped gap_types ever get written there at all).
    Mutates and returns `run` in place — safe here since get_run() builds a
    fresh dict from a fresh DB read every call, never a cached/shared one."""
    gaps = run.get("semantic_gaps") or []
    if not gaps:
        return run

    jsonld = (run.get("generated_schema") or {}).get("jsonld") or {}
    filled_property_names = {
        prop.get("name") for prop in jsonld.get("additionalProperty") or [] if isinstance(prop, dict)
    }

    for gap in gaps:
        prop_name = _gap_type_to_property(gap.get("gap_type"))
        gap["filled"] = bool(prop_name) and prop_name in filled_property_names and gap.get("suggested_fill") is not None

    return run


def _build_ai_inferred_fields(run: dict) -> list[dict]:
    """Every additionalProperty entry that exists ONLY because an LLM
    inferred it to fill a gap — never sourced from the merchant's actual
    input data — for Control Room's "AI-inferred content" section (Screen
    3). Same cross-reference as _annotate_gaps_with_filled_status(), just
    projected into the shape that section needs instead of annotating the
    gaps themselves. `value` is read from the CURRENT additionalProperty
    entry (not the gap's own suggested_fill) since self_correct_node can
    rewrite additionalProperty text after Schema Synthesis first wrote it —
    this must reflect what's actually in the schema being reviewed.
    `verified` is always False here: this describes a not-yet-decided run,
    and whether a field has since been confirmed/edited/removed is
    per-approval-decision state the frontend tracks locally until it's
    submitted via POST /api/approve's inferred_decisions."""
    gaps = run.get("semantic_gaps") or []
    if not gaps:
        return []

    jsonld = (run.get("generated_schema") or {}).get("jsonld") or {}
    properties_by_name = {
        prop.get("name"): prop for prop in jsonld.get("additionalProperty") or [] if isinstance(prop, dict)
    }

    fields = []
    for gap in gaps:
        if gap.get("suggested_fill") is None:
            continue
        prop_name = _gap_type_to_property(gap.get("gap_type"))
        prop = properties_by_name.get(prop_name) if prop_name else None
        if prop is None:
            continue
        fields.append({
            "gap_type": gap["gap_type"],
            "property_name": prop_name,
            "value": prop.get("value"),
            "source": "ai_inferred",
            "verified": False,
        })
    return fields


@app.get("/api/run/{run_id}")
def get_run_endpoint(run_id: str) -> dict:
    """Returns the full pipeline run — see UI_DESIGN_SPEC.md's Screen 2 data
    mapping table for how each field feeds the Workbench screen. Also feeds
    Control Room (Screen 3): ai_inferred_fields drives the "AI-inferred
    content" section there, surfaced regardless of guardrail outcome since
    an ungrounded LLM inference is a review concern independent of whether
    it happened to also trip a guardrail. 404 if run_id doesn't exist."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No enrichment run found for run_id={run_id!r}.")
    run = _annotate_gaps_with_filled_status(run)
    run["ai_inferred_fields"] = _build_ai_inferred_fields(run)
    return run


# ═══════════════════════════════════════════════════════
# Approval (Control Room)
# ═══════════════════════════════════════════════════════

class ApprovalEditInput(BaseModel):
    """One guardrail violation the merchandiser fixed via the override editor.
    field_path is the same dotted/bracketed path guardrails/deterministic.py's
    _iter_text_fields produces on each violation (e.g. "$.additionalProperty[0].value")
    — get_at_path/set_at_path (guardrails/deterministic.py) resolve it against
    the run's generated_schema.jsonld."""

    field_path: str = Field(min_length=1)
    corrected: str = Field(min_length=1)
    check_type: str = ""


_VALID_INFERRED_DECISIONS = {"confirmed", "edited", "removed"}


class ApproveRequest(BaseModel):
    decision: str
    user_id: str = "merchandiser_01"
    edits: list[ApprovalEditInput] = Field(default_factory=list)
    notes: str | None = None  # required (frontend-enforced) rejection reason when decision="rejected"
    # Keyed by additionalProperty name (e.g. "careInstructions"), one entry
    # per ai_inferred_fields item GET /api/run/{run_id} returned — the
    # merchandiser's per-field disposition on Control Room's "AI-inferred
    # content" section. "edited" fields also show up in `edits` above (the
    # property_name's field_path resolves the same way any other edit
    # does); this dict is what distinguishes "edited" from "confirmed"
    # verbatim, and drives "removed" stripping the property outright.
    inferred_decisions: dict[str, str] = Field(default_factory=dict)


@app.post("/api/approve/{run_id}")
def approve_run_endpoint(run_id: str, payload: ApproveRequest) -> dict:
    """Records a merchandiser's approve/reject/override decision on a run
    (Control Room screen). Any `edits` are applied to a copy of the run's
    JSON-LD to produce approved_schema, and each is also saved to the
    preference store under node_type="schema_synthesis" (the node that
    produced the schema being corrected) so future schema_synthesis runs for
    the same category retrieve it as a few-shot example — see
    memory/preference_store.py's retrieve_preferences and
    graph/nodes.py's schema_synthesis_node. Also processes inferred_decisions
    — Control Room's AI-inferred content section (see _build_ai_inferred_fields):
    a "removed" property is stripped from approved_jsonld.additionalProperty
    entirely (better no care instructions than wrong ones); "edited" needs no
    action here beyond what `edits` already does (same field_path mechanism);
    "confirmed" changes nothing about the schema, only gets logged + persisted
    as a human-verification record. 404 if run_id doesn't exist, 400 for a
    malformed decision, an unrecognized inferred_decisions value, or an edit
    whose field_path isn't in this run's schema."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No enrichment run found for run_id={run_id!r}.")

    invalid_decisions = set(payload.inferred_decisions.values()) - _VALID_INFERRED_DECISIONS
    if invalid_decisions:
        raise HTTPException(
            status_code=400,
            detail=f"inferred_decisions values must be one of {sorted(_VALID_INFERRED_DECISIONS)}, "
                   f"got {sorted(invalid_decisions)}.",
        )

    jsonld = (run.get("generated_schema") or {}).get("jsonld") or {}
    approved_jsonld = copy.deepcopy(jsonld)
    category = run.get("category") or ""

    edits_payload: dict = {}
    for edit in payload.edits:
        original = get_at_path(jsonld, edit.field_path)
        if original is None:
            raise HTTPException(
                status_code=400,
                detail=f"field_path {edit.field_path!r} not found in this run's schema.",
            )
        set_at_path(approved_jsonld, edit.field_path, edit.corrected)
        edits_payload[edit.field_path] = {
            "original": original, "corrected": edit.corrected, "check_type": edit.check_type,
        }

        if str(original).strip() != edit.corrected.strip():
            try:
                save_correction(
                    "schema_synthesis", category, str(original), edit.corrected,
                    payload.user_id, correction_type=edit.check_type,
                )
            except Exception:
                logger.warning(
                    "save_correction failed for run_id=%s field_path=%s; the schema "
                    "edit still applies, only the preference-store write was skipped.",
                    run_id, edit.field_path, exc_info=True,
                )

    removed_property_names = {
        prop_name for prop_name, decision in payload.inferred_decisions.items() if decision == "removed"
    }
    if removed_property_names:
        approved_jsonld["additionalProperty"] = [
            prop for prop in approved_jsonld.get("additionalProperty") or []
            if not (isinstance(prop, dict) and prop.get("name") in removed_property_names)
        ]

    for prop_name, decision in payload.inferred_decisions.items():
        if decision == "confirmed":
            logger.info(
                "run_id=%s: AI-inferred property %r confirmed correct by %s.",
                run_id, prop_name, payload.user_id,
            )

    approved_schema = None
    if edits_payload or removed_property_names:
        approved_schema = dict(run["generated_schema"])
        approved_schema["jsonld"] = approved_jsonld

    try:
        save_approval(
            run_id, payload.decision, edits_payload or None, payload.user_id,
            approved_schema=approved_schema, notes=payload.notes,
            inferred_decisions=payload.inferred_decisions or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return get_run(run_id)


# ═══════════════════════════════════════════════════════
# Rerun (reject -> re-run with feedback)
# ═══════════════════════════════════════════════════════

class RerunRequest(BaseModel):
    feedback: str = Field(min_length=1)


@app.post("/api/rerun/{run_id}")
def rerun_endpoint(run_id: str, payload: RerunRequest) -> dict:
    """Re-runs the full pipeline for the same product a rejected run
    belongs to, with `feedback` injected into schema_synthesis_node and
    multimodal_tagger_node's prompts (graph/pipeline.py's AEOState
    docstring explains why only those two). Reads "the same data" from
    db.get_product_raw_inputs() — the product's current stored inputs, not
    a snapshot of what this specific run originally used (enrichment_runs
    doesn't keep one — see that function's docstring); correct for the
    reject-then-immediately-rerun flow this exists for, since nothing else
    has re-ingested the product in between. Runs synchronously — a rerun is
    a single-product pipeline invocation (~15-30s), same cost as what
    POST /api/batch backgrounds for a whole batch, but small enough here
    that the response can just be the finished result. 404 if run_id or its
    product no longer exists."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No enrichment run found for run_id={run_id!r}.")

    product = get_product_raw_inputs(run["product_id"])
    if product is None:
        raise HTTPException(status_code=404, detail=f"No product found for product_id={run['product_id']!r}.")

    initial_state = build_initial_state(product, rejection_feedback=payload.feedback)
    pipeline = build_default_pipeline()
    result = pipeline.invoke(initial_state)

    try:
        save_correction(
            "schema_synthesis", product.get("category") or "",
            "previous description", payload.feedback, "merchandiser_01",
            correction_type="rejection_feedback",
        )
    except Exception:
        logger.warning(
            "save_correction failed for rejection feedback on product_id=%s; the "
            "re-run still completed, only the preference-store write was skipped.",
            run["product_id"], exc_info=True,
        )

    new_run_id = result.get("run_id")
    if not new_run_id:
        raise HTTPException(status_code=500, detail="Re-run completed but produced no run_id (persistence failed).")
    return {"run_id": new_run_id}


# ═══════════════════════════════════════════════════════
# Products / History
# ═══════════════════════════════════════════════════════

@app.get("/api/schema/{product_id}")
def get_schema_endpoint(product_id: str) -> dict:
    """Latest approved JSON-LD for a product — the corrected version if the
    approval had edits, otherwise the run's own generated schema (see
    db.get_latest_approved_schema). 404 if the product doesn't exist or has
    no approved run yet; used by Control Room's "API Endpoint" delivery
    option and can be polled by a storefront integration directly."""
    schema = get_latest_approved_schema(product_id)
    if schema is None:
        raise HTTPException(
            status_code=404,
            detail=f"No approved schema found for product_id={product_id!r}.",
        )
    return schema


@app.get("/api/products")
def get_products_endpoint() -> list[dict]:
    """One row per product for the History screen's Products List view —
    see db.get_products_list for the run_count/last_run_at/latest_status
    rollup. Never 404s — an empty list is a valid "nothing ingested yet"
    answer, same philosophy as GET /api/analytics."""
    return get_products_list()


@app.get("/api/products/{product_id}/runs")
def get_product_runs_endpoint(product_id: str) -> dict:
    """Every run for one product (newest first), for History's Run Detail
    view — each run carries its full Phase 1/2/3 output so "View JSON-LD"/
    "View insights"/"View violations" can render straight from this payload,
    no per-run follow-up fetch. Also includes the product's current raw
    inputs (raw_inputs) so "Edit & reprocess" can pre-fill the Ingestion
    Console without a second request. 404 if the product doesn't exist."""
    product = get_product_raw_inputs(product_id)
    if product is None:
        raise HTTPException(status_code=404, detail=f"No product found for product_id={product_id!r}.")

    runs = get_run_history(product_id)
    latest = runs[0] if runs else None

    return {
        "product_id": product_id,
        "product_name": (latest.get("migrated_fields") or {}).get("title", "") if latest else "",
        "brand": product["brand"],
        "category": product["category"],
        "total_runs": len(runs),
        "raw_inputs": {
            "raw_seo_meta": product["raw_seo_meta"],
            "raw_reviews": product["raw_reviews"],
            "raw_design_copy": product["raw_design_copy"],
            "raw_product_description": product["raw_product_description"],
        },
        "runs": runs,
    }


def _format_legal_guidance() -> str:
    """Every legal_compliance_matrix.json rule, trimmed to just the fields
    useful for prose (drop `patterns`/`action`, which are for the code-side
    matcher in guardrails/deterministic.py, not the LLM). Static per call —
    the file is small (~8KB) and this endpoint is human-triggered and rare,
    so it's read fresh each time rather than cached, matching
    guardrails/deterministic.py's own _load_legal_rules()."""
    rules = json.loads(LEGAL_MATRIX_PATH.read_text(encoding="utf-8"))["rules"]
    return "\n".join(
        f"{r['rule_id']} ({r['category']}, {r['severity']}): {r['description']} — {r.get('guidance', '')}"
        for r in rules
    )


class SuggestFixRequest(BaseModel):
    """The violation the merchandiser clicked "Fix with AI" on — the
    frontend already has this object (it rendered the ledger row), so it's
    passed through rather than re-derived server-side."""

    field_path: str = Field(min_length=1)
    check_type: str = ""
    description: str = ""


@app.post("/api/run/{run_id}/suggest-fix")
def suggest_fix_endpoint(run_id: str, payload: SuggestFixRequest) -> dict:
    """On-demand, single-field AI fix suggestion for the Control Room's
    override editor — never persists anything and never touches the run;
    the merchandiser still reviews/edits the suggestion and applies it
    through the existing POST /api/approve flow, exactly like a manually
    typed fix. Grounds the suggestion in the same context sources the
    pipeline itself already assembles elsewhere: brand voice
    (guardrails/llm_judge.py's load_brand_voice_context, also used by the
    Pass 2 judge), the full legal/compliance guidance text, a source-data
    summary for factual grounding (build_source_summary), and past
    merchandiser corrections for this category (memory.retrieve_preferences).
    404 if run_id doesn't exist, 400 if field_path isn't in this run's
    schema. Returns {"suggested": None} — not an error — if the LLM is
    unavailable or the call fails, matching graph/llm.py's call_llm()
    degrade-gracefully behavior, so the merchandiser can still fall back to
    typing a fix by hand."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"No enrichment run found for run_id={run_id!r}.")

    jsonld = (run.get("generated_schema") or {}).get("jsonld") or {}
    flagged_text = get_at_path(jsonld, payload.field_path)
    if flagged_text is None:
        raise HTTPException(
            status_code=400,
            detail=f"field_path {payload.field_path!r} not found in this run's schema.",
        )

    category = run.get("category") or ""
    prompt = SUGGEST_FIELD_FIX.format(
        field_path=payload.field_path,
        flagged_text=str(flagged_text),
        check_type=payload.check_type or "unspecified",
        violation_description=payload.description or "(no description provided)",
        guardrail_guidance=_format_legal_guidance(),
        brand_voice=load_brand_voice_context(),
        source_summary=build_source_summary(run),
        memory_context=retrieve_preferences("schema_synthesis", category, str(flagged_text)) or "(none yet)",
    )

    with llm_call("suggest_fix"):
        suggestion = call_llm(prompt)
    suggested = suggestion.strip() if isinstance(suggestion, str) and suggestion.strip() else None
    return {"suggested": suggested}


# ═══════════════════════════════════════════════════════
# Batch ingestion
# ═══════════════════════════════════════════════════════

class BatchProductInput(BaseModel):
    """Same raw-input shape as a single-product ingestion (and as
    data/sample_products.json / data/test_data_exhaustive.json entries).
    Only product_id is strictly validated here — it's the key
    update_batch_item() matches on, so it must be non-empty for that
    product's result to be recorded at all. brand is left unvalidated on
    purpose: db.save_product() already raises its own error for a missing
    brand on a new product, and that error should become THIS product's
    'failed' batch item (see _process_batch), not a 422 that rejects
    everyone else's products in the same request."""

    product_id: str = Field(min_length=1)
    brand: str = ""
    category: str = ""
    raw_seo_meta: str = ""
    raw_reviews: str | None = None
    raw_design_copy: str | None = None
    raw_product_description: str = ""


class BatchCreateRequest(BaseModel):
    products: list[BatchProductInput] = Field(min_length=1)


def _process_batch(batch_id: str, products: list[BatchProductInput]) -> None:
    """The background job POST /api/batch schedules. Runs products one at a
    time — a batch has no internal concurrency — and isolates failures per
    product: one bad product records a 'failed' item and the batch moves on,
    it doesn't abort the rest."""
    pipeline = build_default_pipeline()

    for product in products:
        product_dict = product.model_dump()
        try:
            save_product({
                "product_id": product.product_id,
                "brand": product.brand,
                "category": product.category,
                "raw_seo_meta": product.raw_seo_meta,
                "raw_reviews": product.raw_reviews,
                "raw_design_copy": product.raw_design_copy,
                "raw_product_desc": product.raw_product_description,
            })
            result, skill_time, llm_time = run_pipeline_with_timing(
                pipeline, build_initial_state(product_dict),
            )
            update_batch_item(
                batch_id, product.product_id,
                status="completed", run_id=result.get("run_id"),
                skill_time_seconds=skill_time, llm_time_seconds=llm_time,
            )
        except Exception as exc:
            logger.exception(
                "Batch item failed: batch_id=%s product_id=%s", batch_id, product.product_id,
            )
            update_batch_item(batch_id, product.product_id, status="failed", error=str(exc))


@app.post("/api/batch")
def create_batch_endpoint(payload: BatchCreateRequest, background_tasks: BackgroundTasks) -> dict:
    """Creates the batch (and its per-product 'pending' items) synchronously
    so the response's batch_id is immediately pollable, then hands the
    actual pipeline runs to a background task. Returns 202-shaped data with
    a 200 status — see GET /api/batch/{batch_id} for progress."""
    batch_id = create_batch([p.product_id for p in payload.products])
    background_tasks.add_task(_process_batch, batch_id, payload.products)
    return {"batch_id": batch_id, "status": "processing", "total_products": len(payload.products)}


@app.get("/api/batch/{batch_id}")
def get_batch_endpoint(batch_id: str) -> dict:
    """Returns the batch's status/counters plus every item's status and
    (once completed) its skill_time_seconds/llm_time_seconds split — the
    data that shows the LLM call, not the skill layer, is the slow part.
    404 if batch_id doesn't exist."""
    batch = get_batch(batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail=f"No batch found for batch_id={batch_id!r}.")
    return batch


# ═══════════════════════════════════════════════════════
# Analytics
# ═══════════════════════════════════════════════════════

@app.get("/api/analytics")
def get_analytics_endpoint() -> dict:
    """Aggregates db.get_analytics() (SQL — products/guardrails/gaps/
    violations/timing) with memory.get_correction_counts_by_date()
    (ChromaDB — the preference store's own corrections-over-time series)
    into the one payload the Analytics screen renders. Never 404s — an
    empty database is a valid state (zero counts, empty series), not an
    error, since this reflects the whole system rather than one entity
    that could be missing."""
    analytics = get_analytics()
    analytics["corrections_over_time"] = get_correction_counts_by_date()
    return analytics
