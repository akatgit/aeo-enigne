"""
AEO Content Enrichment Engine — Graph nodes.

Wires the skill modules in skills/ into LangGraph node functions, following
the 3-step pattern from SYSTEM-PROMPT.md:

    1. skill.preprocess(...)                         — deterministic, no LLM
    2. IF preprocessed["needs_llm"]: build a prompt from RAG + memory context,
       call the LLM
    3. skill.postprocess(preprocessed, llm_output) -> return {"output_key": result}

call_llm (graph/llm.py) is a real LLM client dispatched from settings.LLM_MODEL.
memory.preference_store.retrieve_preferences is real too — see the module-level
docstring below for how each node picks its query_text/product_category.
`retrieve` (RAG) wraps rag.retriever.retrieve — each call site passes the
content actually being processed (design copy, reviews, product description,
...) as the semantic query, plus which corpus to search (brand_taxonomy or
approved_schemas). Every skill's preprocess()/postprocess() pair is fully
deterministic, so these nodes already produce complete, structured output
even when the LLM is unavailable or unconfigured; only the LLM-authored
fields (description prose, sizing guidance text, gap suggested_fill, etc.)
stay empty in that case.

Preference-memory query construction, per node: each node queries
memory_store with its own primary content — the thing a past correction
would have been made about — not a generic summary:
    - review_synthesizer: raw_reviews (truncated)
    - multimodal_tagger:  design copy (from preprocessed, already normalized)
    - gap_finder:         raw_product_description
    - schema_synthesis:   raw_product_description
product_category comes from migrated_fields["category"] — but that's a Phase 1
OUTPUT, and review_synthesizer/multimodal_tagger run in PARALLEL with
seo_migrator (see graph/pipeline.py's START fan-out), so it isn't reliably
populated yet when those two run. They query with product_category="" (node_type
filter only); gap_finder and schema_synthesis run after Phase 1 completes, so
they use the real category.

guardrail_check runs the two-pass guardrail layer: Pass 1
(guardrails.deterministic, zero LLM) always runs first, then Pass 2
(guardrails.llm_judge) runs on top of it — see guardrail_check_node.
self_correct is skill-first too: guardrails.self_correct.apply_code_fixes()
(zero LLM) runs before run_llm_fix(), which only ever sees violations code
couldn't resolve — see self_correct_node.

Nodes backed by an existing skill module: seo_migrator, review_synthesizer,
gap_finder, schema_synthesis, multimodal_tagger. human_review has no skill
module — it's a thin persistence step (see human_review_node) that snapshots
the full pipeline state to the database via db.save_enrichment_run before
handing off to whatever UI/API layer collects the actual approve/reject
decision (db.save_approval, called separately, outside the graph).

Note on the self_correct -> schema_synthesis edge (graph/pipeline.py, frozen):
self_correct_node installs its corrected schema back into
state["generated_schema"], but schema_synthesis_node always rebuilds
schema["jsonld"] fresh from migrated_fields/review_insights/etc. — it has no
retry-awareness yet, so a second pass through it would currently discard
self_correct's edits rather than re-validate them. Making schema_synthesis
retry-aware is a follow-up, not attempted here.
"""
from skills import (
    SEOMigratorSkill,
    ReviewSynthesizerSkill,
    GapFinderSkill,
    SchemaSynthesisSkill,
    MultiModalTaggerSkill,
)
from db import save_enrichment_run
from memory import retrieve_preferences
from rag import APPROVED_SCHEMAS_COLLECTION, BRAND_TAXONOMY_COLLECTION
from rag import retrieve as _rag_retrieve
from .llm import call_llm
from .pipeline import AEOState, build_pipeline

# guardrails.llm_judge imports graph.llm, and importing graph.llm always runs
# graph/__init__.py first (which imports this module) — a top-level `from
# guardrails import ...` here would be circular. Deferred into
# guardrail_check_node() instead, where both packages are already loaded.
# memory.preference_store has no such dependency (only rag + stdlib), so
# retrieve_preferences is imported directly above.

_QUERY_TEXT_LIMIT = 500


def _truncate(text: str, limit: int = _QUERY_TEXT_LIMIT) -> str:
    return (text or "")[:limit]


# ═══════════════════════════════════════════════════════
# RAG retrieval
# ═══════════════════════════════════════════════════════

def retrieve(query: str, collection: str = BRAND_TAXONOMY_COLLECTION) -> str:
    """Query `collection` (rag.retriever.BRAND_TAXONOMY_COLLECTION or
    APPROVED_SCHEMAS_COLLECTION) for the chunks most relevant to `query`,
    joined into one string ready for a skill's build_llm_context(). Returns
    "" if the corpus hasn't been loaded or the query is empty — matches
    rag.retriever.retrieve()'s own "no grounding available, not an error"
    contract, same failure philosophy as memory.retrieve_preferences and
    graph.llm.call_llm elsewhere in this module."""
    return "\n\n".join(_rag_retrieve(query, collection))


# ═══════════════════════════════════════════════════════
# Phase 1 — Parallel extraction nodes
# ═══════════════════════════════════════════════════════

def seo_migrator_node(state: AEOState) -> dict:
    skill = SEOMigratorSkill()

    preprocessed = skill.preprocess(
        state["raw_seo_meta"],
        state.get("raw_product_description", ""),
    )

    llm_output = None
    if preprocessed["needs_llm"]:
        rag_context = retrieve(_truncate(state["raw_seo_meta"]))
        prompt = skill.build_llm_context(preprocessed, rag_context)
        llm_output = call_llm(prompt)

    result = skill.postprocess(preprocessed, llm_output)
    return {"migrated_fields": result}


def review_synthesizer_node(state: AEOState) -> dict:
    skill = ReviewSynthesizerSkill()

    preprocessed = skill.preprocess(state["raw_reviews"])

    llm_output = None
    if preprocessed["needs_llm"]:
        rag_context = retrieve(_truncate(state.get("raw_reviews")))
        # Parallel with seo_migrator (see module docstring) -> category unknown yet.
        memory_context = retrieve_preferences(
            "review_synthesizer", "", _truncate(state.get("raw_reviews")),
        )
        prompt = skill.build_llm_context(preprocessed, rag_context, memory_context)
        llm_output = call_llm(prompt)

    result = skill.postprocess(preprocessed, llm_output)
    return {"review_insights": result}


def multimodal_tagger_node(state: AEOState) -> dict:
    skill = MultiModalTaggerSkill()

    preprocessed = skill.preprocess(
        state.get("raw_design_copy"),
        state.get("raw_product_description", ""),
    )

    llm_output = None
    if preprocessed["needs_llm"]:
        rag_context = retrieve(_truncate(preprocessed["design_copy"]))
        # Parallel with seo_migrator (see module docstring) -> category unknown yet.
        memory_context = retrieve_preferences(
            "multimodal_tagger", "", _truncate(preprocessed["design_copy"]),
        )
        prompt = skill.build_llm_context(
            preprocessed, rag_context, memory_context, feedback=state.get("rejection_feedback"),
        )
        llm_output = call_llm(prompt)

    result = skill.postprocess(preprocessed, llm_output)
    return {"multimodal_tags": result}


# ═══════════════════════════════════════════════════════
# Phase 2 — Sequential analysis (depends on Phase 1 outputs)
# ═══════════════════════════════════════════════════════

def gap_finder_node(state: AEOState) -> dict:
    skill = GapFinderSkill()

    preprocessed = skill.preprocess(
        state.get("migrated_fields"),
        state.get("review_insights"),
        state.get("multimodal_tags"),
        state.get("raw_product_description", ""),
    )

    llm_output = None
    if preprocessed["needs_llm"]:
        rag_context = retrieve(_truncate(state.get("raw_product_description")))
        # Runs after Phase 1 completes (see module docstring) -> real category available.
        category = (state.get("migrated_fields") or {}).get("category", "")
        memory_context = retrieve_preferences(
            "gap_finder", category, _truncate(state.get("raw_product_description")),
        )
        prompt = skill.build_llm_context(
            preprocessed, rag_context, memory_context,
            state.get("raw_product_description", ""),
        )
        llm_output = call_llm(prompt)

    result = skill.postprocess(preprocessed, llm_output)
    return {"semantic_gaps": result}


# ═══════════════════════════════════════════════════════
# Phase 3 — Synthesis
# ═══════════════════════════════════════════════════════

def schema_synthesis_node(state: AEOState) -> dict:
    skill = SchemaSynthesisSkill()

    preprocessed = skill.preprocess(
        state.get("migrated_fields"),
        state.get("review_insights"),
        state.get("multimodal_tags"),
        state.get("semantic_gaps"),
        state.get("product_id", ""),
    )

    llm_output = None
    if preprocessed["needs_llm"]:
        product_context = _truncate(state.get("raw_product_description"))
        schema_examples = retrieve(product_context, APPROVED_SCHEMAS_COLLECTION)
        rag_context = retrieve(product_context)
        # Runs after Phase 1 completes (see module docstring) -> real category available.
        category = (state.get("migrated_fields") or {}).get("category", "")
        memory_context = retrieve_preferences(
            "schema_synthesis", category, _truncate(state.get("raw_product_description")),
        )
        prompt = skill.build_llm_context(
            preprocessed, schema_examples, rag_context, memory_context,
            feedback=state.get("rejection_feedback"),
        )
        llm_output = call_llm(prompt)

    result = skill.postprocess(preprocessed, llm_output or "")
    return {"generated_schema": result}


# ═══════════════════════════════════════════════════════
# Guardrails — two-pass check on the generated schema
# ═══════════════════════════════════════════════════════

def guardrail_check_node(state: AEOState) -> dict:
    """Pass 1 (deterministic, zero LLM) always runs first — it's free and
    catches the hard-rule violations (PII, profanity, legal terms, competitor
    mentions, structural validity, sentiment threshold). Pass 2 (LLM judge)
    always runs after it regardless of Pass 1's outcome, so a single guardrail
    pass surfaces every issue at once rather than trickling them out across
    multiple self-correct retries. guardrail_status is "failed" if either
    pass found anything."""
    from guardrails import run_deterministic_checks, run_llm_judge

    schema = (state.get("generated_schema") or {}).get("jsonld", {})

    violations = run_deterministic_checks(schema)
    violations += run_llm_judge(schema, state)

    return {
        "guardrail_status": "failed" if violations else "passed",
        "guardrail_violations": violations,
    }


# ═══════════════════════════════════════════════════════
# Self-correct — skill-first retry (capped at 1x by route_after_guardrail)
# ═══════════════════════════════════════════════════════

def self_correct_node(state: AEOState) -> dict:
    """Step 1: code strips PII/profanity/competitor names/superlatives from
    the schema — no LLM. Step 2: re-check what's left after that (re-run
    Pass 1 on the fixed schema; carry forward any original Pass-2 violations
    unchanged, since code fixes never touch tone/hallucination/coherence
    issues) and, if anything remains, ask the LLM to fix ONLY those. Step 3:
    increment retry_count. Routing back to schema_synthesis is the static
    self_correct -> schema_synthesis edge in graph/pipeline.py."""
    from guardrails import PASS1_CHECK_TYPES, run_deterministic_checks
    from guardrails.self_correct import apply_code_fixes, run_llm_fix

    schema = (state.get("generated_schema") or {}).get("jsonld", {})
    original_violations = state.get("guardrail_violations") or []

    # Step 1 — code fixes, zero LLM.
    fixed_schema = apply_code_fixes(schema)

    # What's left after step 1.
    remaining_pass1 = run_deterministic_checks(fixed_schema)
    carried_pass2 = [v for v in original_violations if v["check_type"] not in PASS1_CHECK_TYPES]
    remaining_violations = remaining_pass1 + carried_pass2

    # Step 2 — LLM fix, ONLY for what code couldn't touch.
    if remaining_violations:
        llm_fixed_schema = run_llm_fix(fixed_schema, remaining_violations)
        if llm_fixed_schema is not None:
            fixed_schema = llm_fixed_schema

    # Step 3 — increment retry_count.
    generated_schema = dict(state.get("generated_schema") or {})
    generated_schema["jsonld"] = fixed_schema

    return {
        "generated_schema": generated_schema,
        "retry_count": state.get("retry_count", 0) + 1,
    }


# ═══════════════════════════════════════════════════════
# Human review — terminal node (human_review -> END, see graph/pipeline.py)
# ═══════════════════════════════════════════════════════

def human_review_node(state: AEOState) -> dict:
    """Persists a snapshot of the full pipeline state for audit via
    db.save_enrichment_run — best-effort, see that function's docstring for
    why a database outage doesn't crash this node (or the run). The actual
    approve/reject/override decision is collected outside the graph (Control
    Room UI/API, after this node returns) and recorded separately via
    db.save_approval, keyed on the run_id this node returns."""
    run_id = save_enrichment_run(state["product_id"], state)
    return {"run_id": run_id}


# ═══════════════════════════════════════════════════════
# Convenience builders — every caller that just wants "the real pipeline,
# running on this module's node functions" (demo.py, api/main.py's batch
# runner) otherwise has to hand-assemble the same 8-node dict itself.
# ═══════════════════════════════════════════════════════

def build_default_pipeline():
    """Compiled pipeline wired with this module's real node functions."""
    return build_pipeline({
        "seo_migrator": seo_migrator_node,
        "review_synthesizer": review_synthesizer_node,
        "multimodal_tagger": multimodal_tagger_node,
        "gap_finder": gap_finder_node,
        "schema_synthesis": schema_synthesis_node,
        "guardrail_check": guardrail_check_node,
        "self_correct": self_correct_node,
        "human_review": human_review_node,
    })


def build_initial_state(product: dict, rejection_feedback: str | None = None) -> dict:
    """AEOState's raw-input slice from a product dict shaped like
    data/sample_products.json / data/test_data_exhaustive.json entries (or
    a POST /api/batch payload item, which uses the same field names).
    rejection_feedback is set only by POST /api/rerun/{run_id} — see
    AEOState's own docstring (graph/pipeline.py) for which nodes read it."""
    return {
        "product_id": product["product_id"],
        "raw_seo_meta": product.get("raw_seo_meta", ""),
        "raw_reviews": product.get("raw_reviews"),
        "raw_design_copy": product.get("raw_design_copy"),
        "raw_product_description": product.get("raw_product_description", ""),
        "retry_count": 0,
        "rejection_feedback": rejection_feedback,
    }
