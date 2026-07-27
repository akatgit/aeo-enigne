"""
AEO Content Enrichment Engine — repository layer.

Thin, session-scoped functions over the models in db/models.py. Every
function opens its own get_session(), commits, and returns plain
str/dict/list — never a live ORM object — so callers (API handlers, graph
nodes) never touch a session or risk a DetachedInstanceError.

Two different failure philosophies apply, matching the rest of this codebase
(see graph/llm.py's call_llm and memory/preference_store.py's
retrieve_preferences for the same split):
    - save_product / save_approval / get_run_history are explicit actions
      triggered by a human or an API caller — they raise normally so the
      caller (and the user) finds out a write/read failed.
    - save_enrichment_run is a best-effort audit side effect invoked
      automatically from inside the graph (see graph/nodes.py's
      human_review_node). A database outage must not crash a pipeline run
      any more than an LLM outage does, so it logs a warning and returns
      None on failure instead of raising.
"""
import logging
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import delete, func, select

from .models import Approval, Batch, BatchItem, EnrichmentRun, Product, get_session

logger = logging.getLogger(__name__)

_PRODUCT_FIELDS = (
    "sku", "brand", "category",
    "raw_seo_meta", "raw_reviews", "raw_design_copy", "raw_product_desc",
    "source_url", "existing_jsonld",
)

_VALID_DECISIONS = {"approved", "rejected", "override"}
# enrichment_runs.status has no 'override' value — override is a human
# accepting an edited-but-otherwise-fine schema, i.e. an approval variant.
_RUN_STATUS_BY_DECISION = {"approved": "approved", "override": "approved", "rejected": "rejected"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    """ISO-8601 with an explicit UTC offset — never a naive string. SQLite
    has no native timezone-aware datetime type, so a value written via
    _utcnow() through a DateTime(timezone=True) column comes back with
    tzinfo stripped on read-back even though it's UTC; a naive ISO string
    then gets parsed by the browser as LOCAL time (`new Date("...")` with
    no offset suffix), which is wrong everywhere the API server's host
    timezone isn't UTC — e.g. a run created seconds ago rendering as
    "completed 6h ago" on a UTC+5:30 host. Every datetime column in this
    schema is populated via _utcnow(), so a naive value here is always UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _parse_uuid(value: str) -> Optional[uuid.UUID]:
    """A malformed id (not a UUID — e.g. a bad API path param) can never
    match a row; short-circuit before it reaches the DB. Without this,
    GUID.process_bind_param's uuid.UUID(str(value)) call (db/models.py)
    raises ValueError from inside SQLAlchemy statement compilation, surfacing
    as a raw 500 instead of the normal not-found path. Used for run_id,
    batch_id, and any other primary/foreign key taken from an API caller."""
    try:
        return uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        return None


# ═══════════════════════════════════════════════════════
# Products
# ═══════════════════════════════════════════════════════

def save_product(product_data: dict) -> str:
    """Create or update a product, keyed on the business `product_id` (not
    the internal UUID). Only keys present in `product_data` are written on
    update, so partial payloads don't clobber existing fields. Returns the
    product's internal id (str UUID)."""
    product_id = product_data.get("product_id")
    if not product_id:
        raise ValueError("product_data must include 'product_id'.")

    with get_session() as session:
        product = session.execute(
            select(Product).where(Product.product_id == product_id)
        ).scalar_one_or_none()

        if product is None:
            if not product_data.get("brand"):
                raise ValueError("product_data must include 'brand' to create a new product.")
            product = Product(product_id=product_id)
            session.add(product)

        for field in _PRODUCT_FIELDS:
            if field in product_data:
                setattr(product, field, product_data[field])

        session.commit()
        session.refresh(product)
        return str(product.id)


# ═══════════════════════════════════════════════════════
# Enrichment runs
# ═══════════════════════════════════════════════════════

def _infer_run_status(state: dict) -> str:
    decision = state.get("human_decision")
    if decision in ("approved", "override"):
        return "approved"
    if decision == "rejected":
        return "rejected"
    return "review"


def save_enrichment_run(product_id: str, state: dict) -> Optional[str]:
    """Persist a snapshot of the full pipeline state (AEOState) as one
    enrichment_runs row, keyed by the business `product_id`. The product must
    already exist (created via save_product at ingestion time) — this is an
    audit write, not an upsert path for product data.

    Best-effort: logs a warning and returns None on any failure (missing
    product, DB unreachable, etc.) rather than raising, so a persistence
    problem never crashes the pipeline run that's calling it.
    """
    try:
        with get_session() as session:
            product = session.execute(
                select(Product).where(Product.product_id == product_id)
            ).scalar_one_or_none()
            if product is None:
                logger.warning(
                    "save_enrichment_run: no product found for product_id=%r; skipping.", product_id,
                )
                return None

            status = _infer_run_status(state)
            run = EnrichmentRun(
                product_id=product.id,
                migrated_fields=state.get("migrated_fields"),
                review_insights=state.get("review_insights"),
                multimodal_tags=state.get("multimodal_tags"),
                semantic_gaps=state.get("semantic_gaps"),
                generated_schema=state.get("generated_schema"),
                guardrail_status=state.get("guardrail_status") or "pending",
                guardrail_violations=state.get("guardrail_violations") or [],
                retry_count=state.get("retry_count", 0),
                pre_correct_violations=state.get("pre_correct_violations"),
                self_correct_changes=state.get("self_correct_changes"),
                status=status,
            )
            if status in ("approved", "rejected"):
                run.completed_at = _utcnow()

            session.add(run)
            session.commit()
            session.refresh(run)
            return str(run.id)
    except Exception:
        logger.warning("save_enrichment_run failed; continuing without persisting this run.", exc_info=True)
        return None


# ═══════════════════════════════════════════════════════
# Approvals
# ═══════════════════════════════════════════════════════

def save_approval(
    run_id: str,
    decision: str,
    edits: Optional[dict],
    user_id: str,
    *,
    approved_schema: Optional[dict] = None,
    notes: Optional[str] = None,
    inferred_decisions: Optional[dict] = None,
) -> str:
    """Record a human decision on an enrichment run and roll it up onto the
    run itself (status + completed_at), so get_run_history() reflects the
    outcome without re-joining approvals. inferred_decisions is Control
    Room's per-field confirmed/edited/removed disposition on the
    AI-inferred content section — see api/main.py's approve_run_endpoint.
    Returns the new approval's id."""
    if decision not in _VALID_DECISIONS:
        raise ValueError(f"decision must be one of {sorted(_VALID_DECISIONS)}, got {decision!r}.")

    with get_session() as session:
        parsed_id = _parse_uuid(run_id)
        run = session.get(EnrichmentRun, parsed_id) if parsed_id else None
        if run is None:
            raise ValueError(f"No enrichment_run found for run_id={run_id!r}.")

        approval = Approval(
            run_id=run.id,
            decision=decision,
            human_edits=edits,
            approved_schema=approved_schema,
            approved_by=user_id,
            notes=notes,
            inferred_decisions=inferred_decisions,
        )
        session.add(approval)

        run.status = _RUN_STATUS_BY_DECISION[decision]
        run.completed_at = _utcnow()

        session.commit()
        session.refresh(approval)
        return str(approval.id)


# ═══════════════════════════════════════════════════════
# Single-run lookup
# ═══════════════════════════════════════════════════════

def get_run(run_id: str) -> Optional[dict]:
    """Fetch one enrichment run plus its product, for direct by-id lookups
    (e.g. the Workbench screen's GET /api/run/{run_id}). Returns None if
    run_id doesn't exist (or isn't even a well-formed UUID) — the API layer
    maps that to a 404.

    Includes latest_approval (None if never decided) so the Control Room's
    approved/rejected in-place views stay correct across a page refresh —
    "Approved by X at T, N corrections applied" and the saved rejection
    reason both come from here, not just the moment-of-decision response.

    Includes existing_jsonld (None unless this product was ingested via the
    "Scrape URL" tab — see Product.existing_jsonld's docstring, db/models.py)
    so the Workbench can decide whether to show the JSON-LD comparison
    section at all; the section has nothing to compare against otherwise."""
    parsed_id = _parse_uuid(run_id)
    if parsed_id is None:
        return None

    with get_session() as session:
        run = session.get(EnrichmentRun, parsed_id)
        if run is None:
            return None
        product = session.get(Product, run.product_id)

        latest_approval = session.execute(
            select(Approval).where(Approval.run_id == run.id).order_by(Approval.created_at.desc()).limit(1)
        ).scalar_one_or_none()

        return {
            "run_id": str(run.id),
            "product_id": product.product_id,
            "product_name": (run.migrated_fields or {}).get("title", ""),
            "brand": product.brand,
            "category": product.category,
            "existing_jsonld": product.existing_jsonld,
            "migrated_fields": run.migrated_fields,
            "review_insights": run.review_insights,
            "multimodal_tags": run.multimodal_tags,
            "semantic_gaps": run.semantic_gaps,
            "generated_schema": run.generated_schema,
            "guardrail_status": run.guardrail_status,
            "guardrail_violations": run.guardrail_violations,
            "retry_count": run.retry_count,
            "pre_correct_violations": run.pre_correct_violations,
            "self_correct_changes": run.self_correct_changes,
            "status": run.status,
            "created_at": _iso(run.created_at),
            "completed_at": _iso(run.completed_at),
            "latest_approval": {
                "decision": latest_approval.decision,
                "approved_by": latest_approval.approved_by,
                "notes": latest_approval.notes,
                "human_edits": latest_approval.human_edits,
                "approved_schema": latest_approval.approved_schema,
                "inferred_decisions": latest_approval.inferred_decisions,
                "created_at": _iso(latest_approval.created_at),
            } if latest_approval else None,
        }


# ═══════════════════════════════════════════════════════
# Audit history
# ═══════════════════════════════════════════════════════

def get_run_history(product_id: str) -> list[dict]:
    """Return past enrichment runs (newest first) for a product, keyed by the
    business `product_id`, each with its approvals nested inside. Returns []
    if the product doesn't exist — that's a valid "no history" answer, not
    an error, since a not-yet-ingested product simply has none.

    Includes every Phase 1/2/3 output (migrated_fields, review_insights,
    multimodal_tags, semantic_gaps, generated_schema) — not just the schema
    — so the History screen's "View JSON-LD" / "View insights" /
    "View violations" / "View self-correct changes" expanders can render
    straight from this one payload with no follow-up fetch per run."""
    with get_session() as session:
        product = session.execute(
            select(Product).where(Product.product_id == product_id)
        ).scalar_one_or_none()
        if product is None:
            return []

        runs = session.execute(
            select(EnrichmentRun)
            .where(EnrichmentRun.product_id == product.id)
            .order_by(EnrichmentRun.created_at.desc())
        ).scalars().all()

        history = []
        for run in runs:
            approvals = session.execute(
                select(Approval).where(Approval.run_id == run.id).order_by(Approval.created_at.desc())
            ).scalars().all()

            history.append({
                "run_id": str(run.id),
                "status": run.status,
                "migrated_fields": run.migrated_fields,
                "review_insights": run.review_insights,
                "multimodal_tags": run.multimodal_tags,
                "semantic_gaps": run.semantic_gaps,
                "guardrail_status": run.guardrail_status,
                "guardrail_violations": run.guardrail_violations,
                "retry_count": run.retry_count,
                "pre_correct_violations": run.pre_correct_violations,
                "self_correct_changes": run.self_correct_changes,
                "generated_schema": run.generated_schema,
                "created_at": _iso(run.created_at),
                "completed_at": _iso(run.completed_at),
                "approvals": [
                    {
                        "id": str(a.id),
                        "decision": a.decision,
                        "human_edits": a.human_edits,
                        "approved_schema": a.approved_schema,
                        "inferred_decisions": a.inferred_decisions,
                        "approved_by": a.approved_by,
                        "notes": a.notes,
                        "created_at": _iso(a.created_at),
                    }
                    for a in approvals
                ],
            })

        return history


def get_products_list() -> list[dict]:
    """One row per product for the History screen's Products List view —
    run_count, last_run_at, and latest_status (the newest run's status, or
    "no_runs" for a product row with none) rolled up per product.
    product_name comes from the newest run's migrated_fields.title (Product
    itself has no name column — SEO Migrator produces the title, not
    ingestion) and is "" for a product with no runs yet."""
    with get_session() as session:
        products = session.execute(select(Product).order_by(Product.created_at.desc())).scalars().all()

        result = []
        for product in products:
            runs = session.execute(
                select(EnrichmentRun)
                .where(EnrichmentRun.product_id == product.id)
                .order_by(EnrichmentRun.created_at.desc())
            ).scalars().all()
            latest = runs[0] if runs else None

            result.append({
                "product_id": product.product_id,
                "product_name": (latest.migrated_fields or {}).get("title", "") if latest else "",
                "brand": product.brand,
                "category": product.category,
                "run_count": len(runs),
                "last_run_at": _iso(latest.created_at) if latest else None,
                "latest_status": latest.status if latest else "no_runs",
            })

        return result


def get_product_raw_inputs(product_id: str) -> Optional[dict]:
    """The product's CURRENT raw ingestion inputs — used both by "Edit &
    reprocess" (History screen) and POST /api/rerun/{run_id} (reject ->
    re-run with feedback) to pre-fill/re-submit "the same data". Note this
    is the product's latest stored inputs, not a per-run snapshot —
    enrichment_runs doesn't keep its own copy of raw_seo_meta/raw_reviews/
    etc., only their processed OUTPUTS (migrated_fields etc.), so if a
    product was re-ingested with different raw data since a given run, this
    reflects the newer data, not that specific run's. Returns None if the
    product doesn't exist."""
    with get_session() as session:
        product = session.execute(
            select(Product).where(Product.product_id == product_id)
        ).scalar_one_or_none()
        if product is None:
            return None

        return {
            "product_id": product.product_id,
            "brand": product.brand,
            "category": product.category,
            "raw_seo_meta": product.raw_seo_meta,
            "raw_reviews": product.raw_reviews,
            "raw_design_copy": product.raw_design_copy,
            "raw_product_description": product.raw_product_desc,
        }


def get_latest_approved_schema(product_id: str) -> Optional[dict]:
    """The JSON-LD to hand back for GET /api/schema/{product_id} — the
    corrected version from the most recent approval that has one
    (approvals.approved_schema, set when the merchandiser made edits before
    approving), falling back to the run's own generated_schema.jsonld when
    approved with no edits at all. None if the product doesn't exist or has
    no approved run — the caller maps that to a 404."""
    with get_session() as session:
        product = session.execute(
            select(Product).where(Product.product_id == product_id)
        ).scalar_one_or_none()
        if product is None:
            return None

        run = session.execute(
            select(EnrichmentRun)
            .where(EnrichmentRun.product_id == product.id, EnrichmentRun.status == "approved")
            .order_by(EnrichmentRun.created_at.desc())
            .limit(1)
        ).scalar_one_or_none()
        if run is None:
            return None

        approval = session.execute(
            select(Approval).where(Approval.run_id == run.id).order_by(Approval.created_at.desc()).limit(1)
        ).scalar_one_or_none()
        # approvals.approved_schema is stored as the full generated_schema-shaped
        # wrapper ({jsonld, schema_version, properties_mapped, ...} — see
        # api/main.py's POST /api/approve, which builds it via
        # dict(run["generated_schema"]) then overwrites ["jsonld"]), same
        # shape as run.generated_schema itself — so both branches pull
        # ["jsonld"] out the same way rather than one returning the wrapper
        # and the other the bare JSON-LD.
        if approval and approval.approved_schema:
            return approval.approved_schema.get("jsonld")

        return (run.generated_schema or {}).get("jsonld")


# ═══════════════════════════════════════════════════════
# Batches
# ═══════════════════════════════════════════════════════

_BATCH_ITEM_TERMINAL_STATUSES = {"completed", "failed"}


def create_batch(product_ids: list[str]) -> str:
    """Create a batch job with one 'pending' BatchItem per product, in the
    given order (position 0..N-1), so GET /api/batch/{batch_id} shows the
    full checklist immediately and each item flips to completed/failed as
    update_batch_item() works through them. Returns the batch id."""
    if not product_ids:
        raise ValueError("product_ids must be non-empty.")

    with get_session() as session:
        batch = Batch(total_products=len(product_ids))
        session.add(batch)
        session.flush()  # assigns batch.id before the items that reference it

        for position, product_id in enumerate(product_ids):
            session.add(BatchItem(batch_id=batch.id, position=position, product_id=product_id))

        session.commit()
        session.refresh(batch)
        return str(batch.id)


def update_batch_item(
    batch_id: str,
    product_id: str,
    *,
    status: str,
    run_id: Optional[str] = None,
    skill_time_seconds: Optional[float] = None,
    llm_time_seconds: Optional[float] = None,
    error: Optional[str] = None,
) -> None:
    """Mark one product's batch item completed/failed and roll the outcome
    up onto the batch's counters, finalizing batch.status once every item
    has a terminal result. Matches the oldest still-'pending' item for
    (batch_id, product_id) — if a batch payload repeats a product_id, each
    call here resolves the next one in submission order."""
    if status not in _BATCH_ITEM_TERMINAL_STATUSES:
        raise ValueError(f"status must be one of {sorted(_BATCH_ITEM_TERMINAL_STATUSES)}, got {status!r}.")

    with get_session() as session:
        parsed_batch_id = _parse_uuid(batch_id)
        batch = session.get(Batch, parsed_batch_id) if parsed_batch_id else None
        if batch is None:
            raise ValueError(f"No batch found for batch_id={batch_id!r}.")

        item = session.execute(
            select(BatchItem)
            .where(
                BatchItem.batch_id == batch.id,
                BatchItem.product_id == product_id,
                BatchItem.status == "pending",
            )
            .order_by(BatchItem.position)
            .limit(1)
        ).scalar_one_or_none()
        if item is None:
            raise ValueError(f"No pending batch item for batch_id={batch_id!r} product_id={product_id!r}.")

        item.status = status
        item.run_id = _parse_uuid(run_id) if run_id else None
        item.skill_time_seconds = skill_time_seconds
        item.llm_time_seconds = llm_time_seconds
        item.error = error
        item.completed_at = _utcnow()

        if status == "completed":
            batch.completed_products += 1
        else:
            batch.failed_products += 1
        if batch.completed_products + batch.failed_products >= batch.total_products:
            batch.status = "completed"
            batch.completed_at = _utcnow()

        session.commit()


def get_batch(batch_id: str) -> Optional[dict]:
    """Fetch a batch job plus its per-product items (in submission order),
    for GET /api/batch/{batch_id}. Returns None if batch_id doesn't exist
    (or isn't even a well-formed UUID)."""
    parsed_id = _parse_uuid(batch_id)
    if parsed_id is None:
        return None

    with get_session() as session:
        batch = session.get(Batch, parsed_id)
        if batch is None:
            return None

        items = session.execute(
            select(BatchItem).where(BatchItem.batch_id == batch.id).order_by(BatchItem.position)
        ).scalars().all()

        return {
            "batch_id": str(batch.id),
            "status": batch.status,
            "total_products": batch.total_products,
            "completed_products": batch.completed_products,
            "failed_products": batch.failed_products,
            "created_at": _iso(batch.created_at),
            "completed_at": _iso(batch.completed_at),
            "items": [
                {
                    "product_id": item.product_id,
                    "run_id": str(item.run_id) if item.run_id else None,
                    "status": item.status,
                    "skill_time_seconds": item.skill_time_seconds,
                    "llm_time_seconds": item.llm_time_seconds,
                    "error": item.error,
                    "completed_at": _iso(item.completed_at),
                }
                for item in items
            ],
        }


# ═══════════════════════════════════════════════════════
# Analytics
# ═══════════════════════════════════════════════════════

def get_analytics() -> dict:
    """Aggregate stats across every enrichment run and completed batch
    item, for GET /api/analytics. Simple counts are plain SQL; semantic_gaps
    and guardrail_violations are JSON columns, so those are summarized in
    Python after a flat SELECT — portable across SQLite/PostgreSQL (whose
    JSON aggregation functions differ), and this dataset is small enough
    that the portability is worth more than the query-side aggregation."""
    from guardrails.deterministic import PASS1_CHECK_TYPES

    with get_session() as session:
        total_products_enriched = session.execute(
            select(func.count(func.distinct(EnrichmentRun.product_id)))
        ).scalar() or 0

        status_counts = dict(session.execute(
            select(EnrichmentRun.guardrail_status, func.count()).group_by(EnrichmentRun.guardrail_status)
        ).all())

        run_rows = session.execute(
            select(EnrichmentRun.semantic_gaps, EnrichmentRun.guardrail_violations, EnrichmentRun.created_at)
        ).all()

        # Newest-first (for the LIMIT); reversed below for a chronological chart.
        timing_rows = session.execute(
            select(BatchItem.product_id, BatchItem.skill_time_seconds, BatchItem.llm_time_seconds)
            .where(BatchItem.status == "completed", BatchItem.skill_time_seconds.is_not(None))
            .order_by(BatchItem.created_at.desc())
            .limit(50)
        ).all()

    guardrail_pass_fail = {
        "passed": status_counts.get("passed", 0),
        "failed": status_counts.get("failed", 0),
    }

    gap_type_counts: Counter = Counter()
    violations_by_date: dict[str, dict[str, int]] = {}

    for semantic_gaps, guardrail_violations, created_at in run_rows:
        for gap in (semantic_gaps or []):
            gap_type = gap.get("gap_type")
            if gap_type:
                gap_type_counts[gap_type] += 1

        if guardrail_violations:
            date_key = (created_at or _utcnow()).date().isoformat()
            bucket = violations_by_date.setdefault(date_key, {"code_caught": 0, "llm_caught": 0})
            for violation in guardrail_violations:
                key = "code_caught" if violation.get("check_type") in PASS1_CHECK_TYPES else "llm_caught"
                bucket[key] += 1

    return {
        "total_products_enriched": total_products_enriched,
        "guardrail_pass_fail": guardrail_pass_fail,
        "most_common_gap_types": [
            {"gap_type": gap_type, "count": count} for gap_type, count in gap_type_counts.most_common()
        ],
        "violations_by_date": [
            {"date": date, **counts} for date, counts in sorted(violations_by_date.items())
        ],
        "timing_by_product": [
            {"product_id": pid, "skill_time_seconds": skill, "llm_time_seconds": llm}
            for pid, skill, llm in reversed(timing_rows)
        ],
    }


# ═══════════════════════════════════════════════════════
# Admin (Admin screen's "reset all data" action)
# ═══════════════════════════════════════════════════════

def reset_all_data() -> dict:
    """Wipe every product/run/approval/batch row — an explicit, admin-only
    action for resetting a messy dev database back to empty. Deletes in
    explicit dependency order (Approval -> EnrichmentRun -> Product,
    BatchItem -> Batch) rather than relying on the schema's ON DELETE
    CASCADE: that only fires if the database itself enforces foreign keys,
    and SQLite (this project's local dev default) does NOT unless a
    connection-level `PRAGMA foreign_keys=ON` is set, which nothing in this
    codebase does — confirmed by testing this exact function against the
    dev SQLite file, where a bulk delete(Product) alone left every
    EnrichmentRun/Approval row orphaned but undeleted. A bulk delete() also
    bypasses SQLAlchemy's own ORM-level cascade="all, delete-orphan" (that
    only triggers via session.delete() on loaded objects, not a Core-style
    bulk DELETE), so neither mechanism this schema defines actually applies
    here — explicit ordered deletes are correct regardless of which
    database backend or FK-enforcement setting is in effect. Never touches
    `preferences`: that table is schema-parity only and nothing in this
    codebase writes to it (the live preference/memory store is ChromaDB —
    reset separately via rag.rebuild_corpus / memory.clear_preferences, not
    this function). Returns the row counts that were deleted, for the
    caller to report back — an explicit action like save_product, so this
    raises normally rather than degrading silently on failure."""
    with get_session() as session:
        counts = {
            "products": session.execute(select(func.count()).select_from(Product)).scalar() or 0,
            "enrichment_runs": session.execute(select(func.count()).select_from(EnrichmentRun)).scalar() or 0,
            "approvals": session.execute(select(func.count()).select_from(Approval)).scalar() or 0,
            "batches": session.execute(select(func.count()).select_from(Batch)).scalar() or 0,
            "batch_items": session.execute(select(func.count()).select_from(BatchItem)).scalar() or 0,
        }

        session.execute(delete(Approval))
        session.execute(delete(EnrichmentRun))
        session.execute(delete(Product))
        session.execute(delete(BatchItem))
        session.execute(delete(Batch))
        session.commit()

        return counts
