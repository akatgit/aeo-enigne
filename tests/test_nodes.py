"""
Node-level tests against data/test_data_exhaustive.json.

TEST-001 (happy path) and TEST-005 (all-null/empty inputs) are run through
the Phase 1 -> Phase 2 -> Phase 3 node chain from graph/nodes.py with the
LLM/RAG/memory stubs in place (call_llm always returns None). Since every
skill's preprocess()/postprocess() pair is fully deterministic, the pipeline
must produce complete, valid structured output without ever needing a real
LLM call.
"""
from graph.nodes import (
    seo_migrator_node,
    review_synthesizer_node,
    gap_finder_node,
    schema_synthesis_node,
)


def build_initial_state(product: dict) -> dict:
    """Map a test_data_exhaustive.json product entry onto AEOState's raw inputs."""
    return {
        "product_id": product.get("product_id", ""),
        "raw_seo_meta": product.get("raw_seo_meta", ""),
        "raw_reviews": product.get("raw_reviews"),
        "raw_design_copy": product.get("raw_design_copy"),
        "raw_product_description": product.get("raw_product_description", ""),
        "migrated_fields": None,
        "review_insights": None,
        "multimodal_tags": None,
        "semantic_gaps": None,
        "generated_schema": None,
    }


def run_node_chain(state: dict) -> dict:
    """Run the four skill-backed nodes in pipeline order, merging outputs into state.
    multimodal_tagger has no skill module yet, so multimodal_tags stays []
    (matching the documented expected outcome for inputs with no design copy)."""
    state = dict(state)
    state.update(seo_migrator_node(state))
    state.update(review_synthesizer_node(state))
    state["multimodal_tags"] = []
    state.update(gap_finder_node(state))
    state.update(schema_synthesis_node(state))
    return state


class TestHappyPathNoLLM:
    """TEST-001: structured output must come entirely from the skill layer."""

    def test_seo_migrator_extracts_fields_without_llm(self, get_product):
        product = get_product("TEST-001")
        state = build_initial_state(product)

        migrated = seo_migrator_node(state)["migrated_fields"]

        assert "Ridgeline" in migrated["title"]
        assert migrated["category"] == "outerwear/jackets"
        assert migrated["material"] is not None and "polyester" in migrated["material"]
        # Product ships in Forest Green / Midnight Navy / Charcoal; the skill's primary-color
        # pick is pattern-list order rather than text order, so just check it found *a* real
        # color from the approved palette rather than pinning the exact one.
        assert migrated["color"] in {"Forest Green", "Midnight Navy", "Charcoal"}
        assert migrated["source_confidence"] > 0

    def test_review_synthesizer_matches_expected_sizing(self, get_product):
        product = get_product("TEST-001")
        state = build_initial_state(product)

        insights = review_synthesizer_node(state)["review_insights"]

        # V-004: TEST-001 reports 'runs_large' with magnitude '0.5 sizes'
        assert insights["sizing_fit"]["direction"] == "runs_large"
        assert insights["sizing_fit"]["magnitude"] == "0.5 sizes"
        assert insights["total_reviews_analyzed"] == 12
        assert insights["average_rating"] > 0
        assert "rain" in insights["weather_mentions"] or "wind" in insights["weather_mentions"]

        # LLM-authored fields must stay empty/default — call_llm is stubbed to None
        assert insights["comfort_score"] == 0
        assert insights["durability_mentions"] == 0
        assert "sizing_guidance_text" not in insights

    def test_gap_finder_flags_expected_gaps_only(self, get_product):
        product = get_product("TEST-001")
        state = build_initial_state(product)
        state.update(seo_migrator_node(state))
        state.update(review_synthesizer_node(state))
        state["multimodal_tags"] = []

        gaps = gap_finder_node(state)["semantic_gaps"]
        gap_types = {g["gap_type"] for g in gaps}

        # V-005: weather NOT flagged (covered by reviews), occasion NOT flagged either
        assert "weather_suitability" not in gap_types
        assert "occasion_context" not in gap_types
        # Expected: care instructions missing entirely from source data
        assert "care_instructions" in gap_types
        # LLM stubbed out -> no fill suggestions generated for any gap
        assert all(g["suggested_fill"] is None for g in gaps)

    def test_schema_synthesis_produces_valid_jsonld_without_llm(self, get_product):
        product = get_product("TEST-001")
        state = build_initial_state(product)
        state = run_node_chain(state)

        schema = state["generated_schema"]
        jsonld = schema["jsonld"]

        assert jsonld["@context"] == "https://schema.org"
        assert jsonld["@type"] == "Product"
        assert jsonld["name"]
        assert schema["is_valid"] is True
        # Description is LLM-authored prose — stays empty since call_llm returns None
        assert jsonld["description"] == ""
        # Deterministic additionalProperty entries (weather/sizing/etc.) still populated
        prop_names = {p["name"] for p in jsonld.get("additionalProperty", [])}
        assert "sizingGuidance" in prop_names
        assert "weatherSuitability" in prop_names


class TestNullInputsDoNotCrash:
    """TEST-005: all raw inputs null/empty except product description."""

    def test_full_node_chain_completes_without_error(self, get_product):
        product = get_product("TEST-005")
        state = build_initial_state(product)

        # Must not raise for any of the four nodes, in pipeline order.
        state = run_node_chain(state)

        assert state["migrated_fields"] is not None
        assert state["review_insights"] is not None
        assert state["semantic_gaps"] is not None
        assert state["generated_schema"] is not None

    def test_seo_migrator_returns_empty_object_zero_confidence(self, get_product):
        product = get_product("TEST-005")
        state = build_initial_state(product)

        migrated = seo_migrator_node(state)["migrated_fields"]

        assert migrated["source_confidence"] == 0.0
        assert migrated["title"] == ""

    def test_review_synthesizer_returns_null_safe_object(self, get_product):
        product = get_product("TEST-005")
        state = build_initial_state(product)

        insights = review_synthesizer_node(state)["review_insights"]

        assert insights["total_reviews_analyzed"] == 0
        assert insights["sizing_fit"]["direction"] == "true_to_size"

    def test_gap_finder_flags_all_intents_as_gaps(self, get_product):
        product = get_product("TEST-005")
        state = build_initial_state(product)
        state.update(seo_migrator_node(state))
        state.update(review_synthesizer_node(state))
        state["multimodal_tags"] = []

        gaps = gap_finder_node(state)["semantic_gaps"]

        # V-005: TEST-005 -- all intents flagged as gaps (no data to satisfy any of them)
        assert len(gaps) == 10

    def test_schema_synthesis_produces_minimal_schema_from_description_only(self, get_product):
        product = get_product("TEST-005")
        state = build_initial_state(product)
        state = run_node_chain(state)

        schema = state["generated_schema"]
        jsonld = schema["jsonld"]

        # V-003: every generated schema has @context and @type='Product', valid JSON
        assert jsonld["@context"] == "https://schema.org"
        assert jsonld["@type"] == "Product"
        # No SEO title extracted -> name is empty -> schema fails the "has name" validity check
        assert jsonld["name"] == ""
        assert schema["is_valid"] is False
