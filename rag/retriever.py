"""
AEO Content Enrichment Engine — RAG corpus loading and retrieval.

Three grounding corpora, one ChromaDB collection each — source file
locations are config/paths.py's job (shared with the other, non-RAG
consumers of these same files; see that module's docstring for why several
exist):
    - brand_taxonomy    <- config.paths.TAXONOMY_PATH, chunked by category
    - legal_compliance  <- config.paths.COMPLIANCE_MATRIX_PATH, chunked by rule
    - approved_schemas  <- config.paths.SCHEMAS_DIR/*.json, one chunk per whole schema

`retrieve(query, collection, top_k)` is the single read entry point — it's
what graph/nodes.py's `retrieve()` stub will call once this is wired in.
`load_all()` (re)builds every collection from these files and is what
load_corpus.py runs.
"""
import json
import logging
import threading
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError
from chromadb.utils import embedding_functions

from config import settings
from config.paths import COMPLIANCE_MATRIX_PATH, SCHEMAS_DIR, TAXONOMY_PATH

logger = logging.getLogger(__name__)

BRAND_TAXONOMY_COLLECTION = "brand_taxonomy"
LEGAL_COMPLIANCE_COLLECTION = "legal_compliance"
APPROVED_SCHEMAS_COLLECTION = "approved_schemas"

COLLECTIONS = (
    BRAND_TAXONOMY_COLLECTION,
    LEGAL_COMPLIANCE_COLLECTION,
    APPROVED_SCHEMAS_COLLECTION,
)


# ═══════════════════════════════════════════════════════
# Client / embedding function
# ═══════════════════════════════════════════════════════

def _looks_like_real_key(key: Optional[str]) -> bool:
    """.env.example ships a placeholder OPENAI_API_KEY — don't try to use it."""
    return bool(key) and not key.startswith("sk-your-key")


def get_embedding_function():
    """The embedding model is read from .env (settings.EMBEDDING_MODEL) and used
    via OpenAI whenever a real API key is configured. Without one, fall back to
    Chroma's local embedding function so retrieval still works for offline dev."""
    if _looks_like_real_key(settings.OPENAI_API_KEY):
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=settings.OPENAI_API_KEY,
            model_name=settings.EMBEDDING_MODEL,
            dimensions=settings.EMBEDDING_DIMENSIONS,
        )
    return embedding_functions.DefaultEmbeddingFunction()


_client_lock = threading.Lock()
_client_instance: Optional[ClientAPI] = None


def get_client() -> ClientAPI:
    """Persistent ChromaDB client rooted at settings.CHROMA_PERSIST_DIR.
    Built at most once per process, behind an explicit lock (double-checked
    locking, not a bare @lru_cache) — chromadb 1.x's Rust bindings track a
    global registry keyed by persist path
    (SharedSystemClient._identifier_to_system), and constructing more than
    one PersistentClient against the SAME path concurrently corrupts that
    registry, observed as a bare "AttributeError: 'RustBindingsAPI' object
    has no attribute 'bindings'". This genuinely happens in practice:
    graph/pipeline.py's Phase 1 fans out from START to seo_migrator,
    review_synthesizer, and multimodal_tagger in parallel, and each one's
    first, uncached call into retrieve()/retrieve_preferences() can land at
    nearly the same moment. A bare @lru_cache does NOT reliably prevent
    this — Python doesn't guarantee only one thread executes a cached
    function's body when several threads hit a cache miss concurrently, so
    memoization alone still let two threads race into the constructor at
    once; the lock is what actually serializes construction, not the cache."""
    global _client_instance
    if _client_instance is None:
        with _client_lock:
            if _client_instance is None:
                _client_instance = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
    return _client_instance


def get_collection(client: ClientAPI, name: str) -> Collection:
    """Always pass embedding_function explicitly to client.get_collection()
    — chromadb 1.5.9 does NOT reconstruct whatever embedding function a
    collection was actually created with when the argument is omitted; it
    silently defaults to DefaultEmbeddingFunction() (384-dim) instead
    (confirmed via inspect.signature — the parameter's own default value IS
    a DefaultEmbeddingFunction instance). Omitting it here used to mean a
    collection created with OpenAIEmbeddingFunction (1536-dim, whenever a
    real API key is configured) got silently queried with the 384-dim
    default — not an error at get_collection() time, only later as
    "Collection expecting embedding with dimension of 1536, got 384" at
    actual query time, which made it easy to miss. Passing the same
    settings-derived embedding_function on every call (get or create) keeps
    creation and query consistent."""
    if name not in COLLECTIONS:
        raise ValueError(f"Unknown collection '{name}'. Expected one of {COLLECTIONS}.")
    embedding_function = get_embedding_function()
    try:
        return client.get_collection(name=name, embedding_function=embedding_function)
    except NotFoundError:
        return client.get_or_create_collection(name=name, embedding_function=embedding_function)


# ═══════════════════════════════════════════════════════
# Chunking — one function per corpus type
# ═══════════════════════════════════════════════════════

def chunk_brand_taxonomy(path: Path = TAXONOMY_PATH) -> list[dict]:
    """One chunk per product category under `categories` (outerwear, tops, ...),
    plus one chunk per other top-level taxonomy topic (materials, colors, fit
    terminology, etc.) — each chunk is a self-contained, retrievable unit."""
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = []

    for category_name, category_data in data.get("categories", {}).items():
        text = (
            f"Brand taxonomy — product category: {category_name}\n"
            f"Subcategories: {', '.join(category_data.get('subcategories', []))}\n"
            f"Typical attributes: {', '.join(category_data.get('typical_attributes', []))}"
        )
        chunks.append({
            "id": f"taxonomy-category-{category_name}",
            "text": text,
            "metadata": {"section": "categories", "category": category_name},
        })

    topic_sections = {
        "materials": "Approved and prohibited material terminology",
        "style_descriptors": "Approved and avoided style descriptor terminology",
        "color_palette": "Approved color naming convention",
        "fit_terminology": "Sizing and fit vocabulary",
        "occasion_contexts": "Approved occasion / use-case terms",
        "weather_suitability": "Approved weather suitability terms",
        "care_instructions_vocabulary": "Approved care instruction phrases",
    }
    for key, label in topic_sections.items():
        if key not in data:
            continue
        text = f"Brand taxonomy — {label}:\n{json.dumps(data[key], indent=2)}"
        chunks.append({
            "id": f"taxonomy-{key}",
            "text": text,
            "metadata": {"section": key},
        })

    return chunks


def chunk_legal_compliance_matrix(path: Path = COMPLIANCE_MATRIX_PATH) -> list[dict]:
    """One chunk per rule — each is self-contained enough for the guardrail
    LLM judge or a fix-suggestion prompt to ground a single violation on."""
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for rule in data.get("rules", []):
        patterns = ", ".join(rule.get("patterns", [])) or "n/a (semantic check, no fixed patterns)"
        text = (
            f"Rule {rule['rule_id']} — {rule['category']}: {rule['description']}\n"
            f"Severity: {rule['severity']} | Action: {rule['action']}\n"
            f"Flagged patterns: {patterns}\n"
            f"Guidance: {rule['guidance']}"
        )
        chunks.append({
            "id": f"legal-{rule['rule_id']}",
            "text": text,
            "metadata": {
                "rule_id": rule["rule_id"],
                "category": rule["category"],
                "severity": rule["severity"],
            },
        })
    return chunks


def chunk_seed_schemas(dir_path: Path = SCHEMAS_DIR) -> list[dict]:
    """One chunk per approved schema file, as a whole JSON-LD document — these
    are few-shot examples for description writing, not something to split up."""
    chunks = []
    for schema_path in sorted(dir_path.glob("*.json")):
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        text = json.dumps(schema, indent=2)
        chunks.append({
            "id": f"schema-{schema_path.stem}",
            "text": text,
            "metadata": {
                "source_file": schema_path.name,
                "category": schema.get("category", ""),
                "name": schema.get("name", ""),
            },
        })
    return chunks


# ═══════════════════════════════════════════════════════
# Loading
# ═══════════════════════════════════════════════════════

def _load_collection(client: ClientAPI, name: str, chunks: list[dict]) -> Collection:
    collection = get_collection(client, name)
    if chunks:
        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )
    return collection


def load_all(client: Optional[ClientAPI] = None) -> dict[str, int]:
    """(Re)build all three collections from the data/ files. Upsert is
    idempotent by chunk id, so re-running after a data/*.json edit just
    updates the changed chunks. Returns chunk counts per collection."""
    client = client or get_client()

    taxonomy_chunks = chunk_brand_taxonomy()
    legal_chunks = chunk_legal_compliance_matrix()
    schema_chunks = chunk_seed_schemas()

    _load_collection(client, BRAND_TAXONOMY_COLLECTION, taxonomy_chunks)
    _load_collection(client, LEGAL_COMPLIANCE_COLLECTION, legal_chunks)
    _load_collection(client, APPROVED_SCHEMAS_COLLECTION, schema_chunks)

    return {
        BRAND_TAXONOMY_COLLECTION: len(taxonomy_chunks),
        LEGAL_COMPLIANCE_COLLECTION: len(legal_chunks),
        APPROVED_SCHEMAS_COLLECTION: len(schema_chunks),
    }


def rebuild_corpus() -> dict[str, int]:
    """Wipes and rebuilds all three RAG corpora from their data/ source
    files — for the Admin screen's "Rebuild RAG corpus" action. Clears each
    collection first (not just upsert): load_all() alone only upserts by
    chunk id, so a chunk whose source entry was removed from a data/*.json
    file since the last load would otherwise linger indefinitely as a stale
    leftover, never cleaned up. Safe to run any time — nothing here is
    user-entered data, every chunk is always fully reconstructable from
    data/*.json, unlike the `preferences` collection (see
    memory.clear_preferences, a separate and more destructive admin action).
    Returns chunk counts per collection (same shape as load_all())."""
    client = get_client()
    for name in COLLECTIONS:
        try:
            client.delete_collection(name=name)
        except NotFoundError:
            pass
    return load_all(client)


# ═══════════════════════════════════════════════════════
# Retrieval
# ═══════════════════════════════════════════════════════

def retrieve(query: str, collection: str, top_k: int = 3) -> list[str]:
    """Return the top_k most relevant chunk texts for `query` from `collection`.

    `collection` must be one of BRAND_TAXONOMY_COLLECTION, LEGAL_COMPLIANCE_COLLECTION,
    or APPROVED_SCHEMAS_COLLECTION (see COLLECTIONS). Returns [] for an empty
    query or a collection that hasn't been loaded yet — callers (skills'
    build_llm_context()) already treat an empty context string as "no grounding
    available" rather than an error. Also returns [] (rather than raising) if
    ChromaDB itself is unreachable or misconfigured — best-effort prompt
    grounding, same as memory.retrieve_preferences and graph.llm.call_llm;
    a RAG outage must never be why a pipeline node crashes.
    """
    if not query or not query.strip():
        return []

    try:
        client = get_client()
        coll = get_collection(client, collection)
        count = coll.count()
        if count == 0:
            return []
        results = coll.query(query_texts=[query], n_results=min(top_k, count))
    except Exception:
        logger.warning("RAG retrieval failed for collection=%r; continuing without grounding.", collection, exc_info=True)
        return []

    documents = results.get("documents") or []
    return documents[0] if documents else []


def get_by_ids(collection: str, ids: list[str]) -> list[str]:
    """Return chunk texts for the given `ids` directly — an exact lookup,
    not a similarity search — for a caller that already knows exactly which
    chunks it needs every time. graph/nodes.py's multimodal_tagger_node is
    the motivating case: it always needs the same fixed taxonomy sections
    (style_descriptors, occasion_contexts, color_palette, fit_terminology —
    matching skills/multimodal_tagger_skill.py's own _VOCABULARY_SOURCES
    exactly), but retrieve()'s embedding-similarity search doesn't reliably
    rank those specific chunks above unrelated ones for a plain product
    description query (confirmed: it surfaced "tops"/"bottoms" category
    chunks and care-instruction phrases instead), silently grounding the LLM
    on the wrong section of the taxonomy. chunk_brand_taxonomy() gives these
    chunks stable, predictable ids ("taxonomy-{topic_key}"), so a caller that
    knows which topics it needs can just ask for them by id instead of
    trusting similarity ranking to surface them. Returns [] (not raising)
    for a collection that hasn't been loaded yet, a bad id, or any other
    failure — same best-effort philosophy as retrieve(); a RAG outage must
    never be why a pipeline node crashes. Ordering is NOT guaranteed to
    match `ids` (chromadb's .get() doesn't promise it) — fine for this
    caller, which only joins the results into one context string."""
    if not ids:
        return []

    try:
        client = get_client()
        coll = get_collection(client, collection)
        results = coll.get(ids=ids)
    except Exception:
        logger.warning("get_by_ids failed for collection=%r ids=%r; continuing without grounding.", collection, ids, exc_info=True)
        return []

    return results.get("documents") or []


def add_approved_schema(jsonld: dict, *, product_id: str, category: str = "", brand: str = "") -> None:
    """Adds one merchandiser-approved JSON-LD schema to the approved_schemas
    collection — called by api/main.py's POST /api/approve/{run_id} whenever
    a run is approved or overridden (never on reject). Without this, the
    corpus never grows past the 5 static seed_schemas/*.json examples
    load_all() seeds it with, so schema_synthesis_node's retrieve(...,
    APPROVED_SCHEMAS_COLLECTION) call always returns the same handful of
    examples no matter how many real products have since been approved.

    Same chunk shape as chunk_seed_schemas() (the whole JSON-LD document,
    serialized, as one chunk — these are few-shot examples, not something to
    split up) so both seed and merchandiser-approved schemas retrieve
    identically; metadata adds product_id/category/brand (there's no
    source_file for a runtime approval) for a future filtered-retrieval
    feature to key off, same idea as memory.preference_store's node_type/
    product_category `where` filter.

    Keyed by "approved-{product_id}", not run_id: re-approving the same
    product after a reject-then-rerun cycle upserts in place rather than
    accumulating stale duplicate versions of that product's schema.

    Best-effort — logs a warning and returns on failure rather than raising.
    The database (db.save_approval) is the authoritative approval record;
    this is a retrieval-quality enhancement on top of it, so a ChromaDB
    outage must never be why an approval fails to save, same philosophy as
    retrieve()/get_by_ids() above."""
    text = json.dumps(jsonld, indent=2)
    try:
        client = get_client()
        collection = get_collection(client, APPROVED_SCHEMAS_COLLECTION)
        collection.upsert(
            ids=[f"approved-{product_id}"],
            documents=[text],
            metadatas=[{
                "product_id": product_id,
                "category": category or "",
                "brand": brand or "",
                "name": jsonld.get("name", "") or "",
                "source": "merchandiser_approved",
            }],
        )
    except Exception:
        logger.warning(
            "add_approved_schema failed for product_id=%r; the approval itself still saved to the "
            "database, only this RAG-corpus addition was skipped.", product_id, exc_info=True,
        )
