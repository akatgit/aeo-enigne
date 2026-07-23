"""AEO Content Enrichment Engine — guardrail layer."""
from .deterministic import (
    run_deterministic_checks,
    check_pii,
    check_profanity,
    check_legal_terms,
    check_competitor_mentions,
    check_jsonld_structure,
    check_sentiment,
    get_at_path,
    set_at_path,
    PASS1_CHECK_TYPES,
)
from .llm_judge import run_llm_judge, build_source_summary, load_brand_voice_context
from .self_correct import apply_code_fixes, run_llm_fix, compute_schema_diff

__all__ = [
    "run_deterministic_checks",
    "check_pii",
    "check_profanity",
    "check_legal_terms",
    "check_competitor_mentions",
    "check_jsonld_structure",
    "check_sentiment",
    "get_at_path",
    "set_at_path",
    "PASS1_CHECK_TYPES",
    "run_llm_judge",
    "build_source_summary",
    "load_brand_voice_context",
    "apply_code_fixes",
    "run_llm_fix",
    "compute_schema_diff",
]
