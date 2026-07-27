"""
AEO Content Enrichment Engine — preference store (Memory Layer).

Per-node-type scoped correction memory, backed by a ChromaDB "preferences"
collection (see db/init_db.sql's `preferences` table for the reference
schema this mirrors — node_type, product_category, original_value,
corrected_value, corrected_by, is_active).

When a merchandiser overrides a generated field in the Control Room UI,
save_correction() embeds and stores it. retrieve_preferences() filters by
node_type (+ product_category, when known) deterministically via ChromaDB's
metadata `where` clause, THEN does similarity search against query_text
within that filtered set, and formats the results as few-shot text — ready
to drop straight into a skill's build_llm_context() `memory_context`
parameter. Every skill already decides for itself where that text goes in
its own prompt; this module's only job is to produce it.

Retrieval is never fine-tuning — corrections are retrieved as in-context
few-shot examples, per SYSTEM-PROMPT.md's "Memory is retrieval-based, never
fine-tuning" constraint.
"""
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from chromadb.errors import NotFoundError

from rag import get_client, get_embedding_function

logger = logging.getLogger(__name__)

PREFERENCES_COLLECTION = "preferences"

# Mirrors db/init_db.sql's preferences.node_type CHECK constraint.
VALID_NODE_TYPES = {
    "seo_migrator", "review_synthesizer", "multimodal_tagger",
    "gap_finder", "schema_synthesis",
}


def _get_collection():
    """Always pass embedding_function explicitly to client.get_collection()
    — chromadb 1.5.9 does NOT reconstruct whatever embedding function a
    collection was actually created with when the argument is omitted; it
    silently defaults to a 384-dim local default instead, which surfaces
    only later as a dimension-mismatch error at actual query time (see
    rag/retriever.py's get_collection(), same fix for the same issue
    against the brand_taxonomy/legal_compliance/approved_schemas corpora).
    Passing the same settings-derived embedding_function on every call (get
    or create) keeps creation and query consistent."""
    client = get_client()
    embedding_function = get_embedding_function()
    try:
        return client.get_collection(name=PREFERENCES_COLLECTION, embedding_function=embedding_function)
    except NotFoundError:
        return client.get_or_create_collection(name=PREFERENCES_COLLECTION, embedding_function=embedding_function)


def _build_where(node_type: str, product_category: str) -> dict:
    """Deterministic pre-filter: node_type always, product_category when
    known, and always is_active — a deactivated correction must never surface."""
    conditions = [{"node_type": node_type}, {"is_active": True}]
    if product_category:
        conditions.append({"product_category": product_category})
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def _format_few_shot(metadatas: list) -> str:
    blocks = []
    for i, meta in enumerate(metadatas, start=1):
        category = meta.get("product_category") or "general"
        blocks.append(
            f"Example {i} ({category}):\n"
            f"  Before: {meta.get('original_value', '')}\n"
            f"  After:  {meta.get('corrected_value', '')}"
        )
    return "\n\n".join(blocks)


def save_correction(
    node_type: str,
    product_category: str,
    original: str,
    corrected: str,
    user_id: str,
    correction_type: str = "",
) -> str:
    """Embed and store a human correction. Returns the new preference id.

    The corrected value is what gets embedded — it's the "right answer" a
    future prompt's query_text is trying to find a similar match to.
    """
    if node_type not in VALID_NODE_TYPES:
        raise ValueError(f"Unknown node_type '{node_type}'. Expected one of {sorted(VALID_NODE_TYPES)}.")
    if not corrected or not corrected.strip():
        raise ValueError("corrected value must be non-empty — nothing to embed.")

    preference_id = str(uuid.uuid4())
    collection = _get_collection()
    collection.add(
        ids=[preference_id],
        documents=[corrected],
        metadatas=[{
            "node_type": node_type,
            "product_category": product_category or "",
            "correction_type": correction_type or "",
            "original_value": original or "",
            "corrected_value": corrected,
            "corrected_by": user_id,
            "is_active": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }],
    )
    return preference_id


def retrieve_preferences(node_type: str, product_category: str, query_text: str, top_k: int = 3) -> str:
    """Filter by node_type (+ product_category if given) deterministically,
    then similarity-search the remainder against query_text. Returns
    formatted few-shot text, or "" if nothing matches — every skill's
    build_llm_context() already treats an empty memory_context as "no prior
    corrections for this case", not an error. Also returns "" (rather than
    raising) if the store itself is unreachable — this is best-effort prompt
    enrichment, same as graph.llm.call_llm's own failure handling; it must
    never be why a node crashes."""
    if not query_text or not query_text.strip():
        return ""

    try:
        collection = _get_collection()
        if collection.count() == 0:
            return ""

        results = collection.query(
            query_texts=[query_text],
            n_results=top_k,
            where=_build_where(node_type, product_category),
        )
    except Exception:
        logger.warning("Preference retrieval failed; continuing without memory context.", exc_info=True)
        return ""

    metadatas = (results.get("metadatas") or [[]])[0]
    if not metadatas:
        return ""

    return _format_few_shot(metadatas)


def deactivate_preference(preference_id: str) -> bool:
    """Soft-delete: mark a preference inactive rather than removing it, so
    retrieve_preferences() stops surfacing it while keeping the audit trail
    intact. Returns False if the id doesn't exist."""
    collection = _get_collection()
    existing = collection.get(ids=[preference_id])
    if not existing["ids"]:
        return False

    metadata = dict(existing["metadatas"][0])
    metadata["is_active"] = False
    collection.update(ids=[preference_id], metadatas=[metadata])
    return True


def get_correction_counts_by_date() -> list[dict]:
    """All active corrections (any node_type), bucketed by the day they
    were saved. Powers the analytics dashboard's "memory corrections over
    time" chart — a rising line is the feedback loop actually accumulating
    fixes, not any individual correction's content.

    Best-effort: returns [] if the store is unreachable, same as
    retrieve_preferences() — an analytics chart with no data for a moment
    must never be why GET /api/analytics fails outright."""
    try:
        collection = _get_collection()
        if collection.count() == 0:
            return []
        results = collection.get(where={"is_active": True}, include=["metadatas"])
    except Exception:
        logger.warning("Correction history retrieval failed; returning an empty series.", exc_info=True)
        return []

    counts: dict[str, int] = {}
    for meta in results.get("metadatas") or []:
        date_key = (meta.get("created_at") or "")[:10]  # "YYYY-MM-DD" prefix of the ISO string
        if not date_key:
            continue
        counts[date_key] = counts.get(date_key, 0) + 1

    return [{"date": date, "count": count} for date, count in sorted(counts.items())]


def clear_preferences() -> None:
    """Wipes the ENTIRE preferences/correction-memory collection — for the
    Admin screen's "Clear correction memory" action. Unlike
    rag.rebuild_corpus(), this is genuinely irreversible: preference rows
    are accumulated merchandiser corrections, not derived from any static
    file, so nothing can regenerate them afterward. A separate, more
    destructive action on purpose — the admin screen must gate this behind
    its own explicit confirmation, distinct from the RAG corpus rebuild."""
    client = get_client()
    try:
        client.delete_collection(name=PREFERENCES_COLLECTION)
    except NotFoundError:
        pass
