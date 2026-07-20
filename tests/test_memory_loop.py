"""
Tests the memory feedback loop end-to-end: a merchandiser's override on one
product's generated content becomes a stored preference
(memory/preference_store.py, ChromaDB-backed) that a LATER pipeline run for
a similar product retrieves and folds into its LLM prompt via each skill's
build_llm_context(memory_context=...) parameter — and stops being folded in
once deactivated.

Architectural note on why these tests call retrieve_preferences() and
Skill().build_llm_context() DIRECTLY rather than going through
review_synthesizer_node()/multimodal_tagger_node(): those two node
functions always query memory with product_category="" (see
graph/nodes.py's module docstring — they run in Phase 1, in parallel with
seo_migrator, before the category is known). That's the right call for
production (nothing to filter by yet), but it means node-level category
isolation isn't just "not exercised here", it's structurally impossible to
observe through those two node functions — the `where` filter never
includes category for them, so a same-node-type correction from ANY
category is a similarity-ranking candidate, not a deterministically
excluded one. retrieve_preferences() itself DOES support an explicit
category filter (gap_finder_node/schema_synthesis_node use it, once
Phase 1 has completed) and is what actually guarantees isolation — see
tests/test_preference_store.py's test_filters_out_wrong_category_when_
category_given for the same proof at the store level. These tests exercise
that same guarantee, one layer up, through the skill's real
build_llm_context() prompt text (as the task asks for), using a fresh
uuid-suffixed category per test (unique_category, tests/conftest.py) so
results are deterministic regardless of what's accumulated in the shared
persisted store from other test runs.

Each test creates its own correction (rather than sharing one across test
functions) so they run correctly in any order/in isolation, per normal
pytest practice — "the same correction" from the task's Test 2/Test 3
framing is represented as the same category + content, set up fresh each
time.
"""
import pytest

import db
from graph import build_pipeline
from graph.nodes import (
    gap_finder_node,
    guardrail_check_node,
    human_review_node,
    multimodal_tagger_node,
    review_synthesizer_node,
    schema_synthesis_node,
    seo_migrator_node,
    self_correct_node,
)
from memory import deactivate_preference, retrieve_preferences, save_correction
from skills import MultiModalTaggerSkill, ReviewSynthesizerSkill

_ORIGINAL_SIZING_TEXT = "Runs 0.5 sizes large. Consider sizing down if between sizes."
_CORRECTED_SIZING_TEXT = (
    "Runs 0.5 sizes large across the board — size down, especially through the shoulders and sleeves."
)


def _build_initial_state(product: dict) -> dict:
    return {
        "product_id": product["product_id"],
        "raw_seo_meta": product.get("raw_seo_meta", ""),
        "raw_reviews": product.get("raw_reviews"),
        "raw_design_copy": product.get("raw_design_copy"),
        "raw_product_description": product.get("raw_product_description", ""),
        "retry_count": 0,
    }


def _compiled_pipeline():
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


def _save_override_correction(category: str) -> str:
    """Represents a merchandiser's 'approve with override' edit landing in
    the preference store. Returns the new preference id."""
    return save_correction(
        "review_synthesizer", category,
        original=_ORIGINAL_SIZING_TEXT,
        corrected=_CORRECTED_SIZING_TEXT,
        user_id="merchandiser_01",
        correction_type="sizing_guidance",
    )


# ═══════════════════════════════════════════════════════
# Test 1 — Same category propagation
# ═══════════════════════════════════════════════════════


def test_memory_loop_same_category_propagation(get_product, unique_category, isolated_db):
    jackets_category = unique_category  # stands in for "outerwear/jackets"

    # ── Step 1-2: run the full pipeline for TEST-001, approve with override,
    #    save the correction to the preference store. ──
    product_001 = get_product("TEST-001")
    db.save_product({
        "product_id": product_001["product_id"], "brand": product_001["brand"], "category": jackets_category,
    })
    result = _compiled_pipeline().invoke(_build_initial_state(product_001))
    assert result["run_id"] is not None

    approval_id = db.save_approval(
        result["run_id"], decision="override",
        edits={"review_insights.sizing_fit.text": _CORRECTED_SIZING_TEXT},
        user_id="merchandiser_01",
    )
    assert approval_id

    _save_override_correction(jackets_category)

    # ── Step 3: TEST-006 is also outerwear/jackets — process it through the
    #    real review_synthesizer/multimodal_tagger skill layer. ──
    product_006 = get_product("TEST-006")
    review_skill = ReviewSynthesizerSkill()
    review_pre = review_skill.preprocess(product_006["raw_reviews"])
    assert review_pre["needs_llm"] is True  # TEST-006 has >=3 reviews

    tagger_skill = MultiModalTaggerSkill()
    tagger_pre = tagger_skill.preprocess(product_006["raw_design_copy"], product_006["raw_product_description"])
    assert tagger_pre["needs_llm"] is True  # TEST-006 has real design copy

    # ── Step 4: the correction appears in review_synthesizer's prompt. ──
    review_memory_context = retrieve_preferences(
        "review_synthesizer", jackets_category, product_006["raw_reviews"][:500],
    )
    assert _CORRECTED_SIZING_TEXT in review_memory_context

    review_prompt = review_skill.build_llm_context(review_pre, taxonomy_context="", memory_context=review_memory_context)
    assert _CORRECTED_SIZING_TEXT in review_prompt

    # ── Step 5 (V-018): it does NOT appear in multimodal_tagger's prompt —
    #    different node_type, a hard filter (not a ranking), so this holds
    #    regardless of category. ──
    tagger_memory_context = retrieve_preferences(
        "multimodal_tagger", jackets_category, product_006["raw_design_copy"][:500],
    )
    assert _CORRECTED_SIZING_TEXT not in tagger_memory_context

    tagger_prompt = tagger_skill.build_llm_context(tagger_pre, taxonomy_context="", memory_context=tagger_memory_context)
    assert _CORRECTED_SIZING_TEXT not in tagger_prompt


# ═══════════════════════════════════════════════════════
# Test 2 — Cross-category isolation
# ═══════════════════════════════════════════════════════


def test_memory_loop_cross_category_isolation(get_product, unique_category):
    jackets_category = unique_category  # stands in for "outerwear/jackets"

    # ── Step 1: a correction exists for outerwear/jackets. ──
    _save_override_correction(jackets_category)
    assert _CORRECTED_SIZING_TEXT in retrieve_preferences(
        "review_synthesizer", jackets_category, "waterproof jacket sizing feedback",
    )

    # ── Step 2-3: TEST-002 is footwear/sneakers — a different category ->
    #    the correction must not surface for it. ──
    product_002 = get_product("TEST-002")
    assert product_002["category"] == "footwear/sneakers"

    review_memory_context = retrieve_preferences(
        "review_synthesizer", product_002["category"], product_002["raw_reviews"][:500],
    )
    assert _CORRECTED_SIZING_TEXT not in review_memory_context

    review_skill = ReviewSynthesizerSkill()
    review_pre = review_skill.preprocess(product_002["raw_reviews"])
    review_prompt = review_skill.build_llm_context(review_pre, taxonomy_context="", memory_context=review_memory_context)
    assert _CORRECTED_SIZING_TEXT not in review_prompt


# ═══════════════════════════════════════════════════════
# Test 3 — Preference deactivation
# ═══════════════════════════════════════════════════════


def test_memory_loop_deactivation_removes_correction_from_prompt(get_product, unique_category):
    jackets_category = unique_category  # stands in for "outerwear/jackets"

    preference_id = _save_override_correction(jackets_category)
    # Sanity check: it's retrievable before deactivation.
    assert _CORRECTED_SIZING_TEXT in retrieve_preferences(
        "review_synthesizer", jackets_category, "waterproof jacket sizing feedback",
    )

    # ── Step 1: deactivate the correction. ──
    assert deactivate_preference(preference_id) is True

    # ── Step 2: re-run TEST-006, verify the correction is gone from the prompt. ──
    product_006 = get_product("TEST-006")
    review_memory_context = retrieve_preferences(
        "review_synthesizer", jackets_category, product_006["raw_reviews"][:500],
    )
    assert review_memory_context == ""
    assert _CORRECTED_SIZING_TEXT not in review_memory_context

    review_skill = ReviewSynthesizerSkill()
    review_pre = review_skill.preprocess(product_006["raw_reviews"])
    review_prompt = review_skill.build_llm_context(review_pre, taxonomy_context="", memory_context=review_memory_context)
    assert _CORRECTED_SIZING_TEXT not in review_prompt
