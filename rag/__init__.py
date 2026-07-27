"""AEO Content Enrichment Engine — RAG corpus loading and retrieval."""
from .retriever import (
    BRAND_TAXONOMY_COLLECTION,
    LEGAL_COMPLIANCE_COLLECTION,
    APPROVED_SCHEMAS_COLLECTION,
    load_all,
    rebuild_corpus,
    retrieve,
    add_approved_schema,
    get_by_ids,
    get_client,
    get_embedding_function,
)

__all__ = [
    "BRAND_TAXONOMY_COLLECTION",
    "LEGAL_COMPLIANCE_COLLECTION",
    "APPROVED_SCHEMAS_COLLECTION",
    "load_all",
    "rebuild_corpus",
    "retrieve",
    "add_approved_schema",
    "get_by_ids",
    "get_client",
    "get_embedding_function",
]
