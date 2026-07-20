"""
AEO Content Enrichment Engine — RAG corpus loading and retrieval.

Three grounding corpora live in data/, one ChromaDB collection each:
    - brand_taxonomy    <- data/brand_taxonomy.json, chunked by category
    - legal_compliance  <- data/legal_compliance_matrix.json, chunked by rule
    - approved_schemas  <- data/seed_schemas/*.json, one chunk per whole schema

`retrieve(query, collection, top_k)` is the single read entry point — it's
what graph/nodes.py's `retrieve()` stub will call once this is wired in.
`load_all()` (re)builds every collection from the data/ files and is what
load_corpus.py runs.
"""
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError
from chromadb.utils import embedding_functions

from config import settings

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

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


@lru_cache(maxsize=1)
def get_client() -> ClientAPI:
    """Persistent ChromaDB client rooted at settings.CHROMA_PERSIST_DIR.
    Cached to exactly one instance per process — chromadb 1.x's Rust
    bindings track a global registry keyed by persist path
    (SharedSystemClient._identifier_to_system), and if any single
    PersistentClient's teardown fails (observed as a bare
    "AttributeError: 'RustBindingsAPI' object has no attribute 'bindings'"),
    that registry is left corrupted for the rest of the process — every
    subsequent chromadb.PersistentClient(path=...) call against the same
    path then raises even though nothing about the on-disk data changed.
    Every prior call site (retrieve(), _get_collection() in
    memory/preference_store.py, load_corpus.py) called this fresh each
    time, so a single bad teardown used to take down RAG/preference
    retrieval for the rest of the process. One long-lived client avoids
    triggering that path at all."""
    return chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)


def get_collection(client: ClientAPI, name: str) -> Collection:
    """Prefer client.get_collection() (no embedding_function arg) so an
    existing collection always uses whatever embedding function it was
    actually created with — get_or_create_collection's own conflict check
    otherwise raises the moment settings.OPENAI_API_KEY starts looking real
    (_looks_like_real_key) after a collection was already built with
    Chroma's local default, e.g. corpora loaded during offline dev before a
    key was configured (the exact scenario memory/preference_store.py's
    "preferences" collection also hits). Only a genuinely new collection
    falls through to get_or_create_collection with the settings-preferred
    embedding function."""
    if name not in COLLECTIONS:
        raise ValueError(f"Unknown collection '{name}'. Expected one of {COLLECTIONS}.")
    try:
        return client.get_collection(name=name)
    except NotFoundError:
        return client.get_or_create_collection(name=name, embedding_function=get_embedding_function())


# ═══════════════════════════════════════════════════════
# Chunking — one function per corpus type
# ═══════════════════════════════════════════════════════

def chunk_brand_taxonomy(path: Path = DATA_DIR / "brand_taxonomy.json") -> list[dict]:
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


def chunk_legal_compliance_matrix(path: Path = DATA_DIR / "legal_compliance_matrix.json") -> list[dict]:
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


def chunk_seed_schemas(dir_path: Path = DATA_DIR / "seed_schemas") -> list[dict]:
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
