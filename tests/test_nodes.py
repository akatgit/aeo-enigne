"""
Node-level tests against data/test_data_exhaustive.json.

TEST-001 (happy path) and TEST-005 (all-null/empty inputs) are run through
the Phase 1 -> Phase 2 -> Phase 3 node chain from graph/nodes.py with
call_llm stubbed via _stub_call_llm (autouse fixture below) rather than
relying on no API key being configured — this repo's dev .env can have a
real one. schema_synthesis still sees None (its preprocess()/postprocess()
pair is fully deterministic, so the pipeline produces complete, valid
structured output without a real LLM call for it). seo_migrator,
review_synthesizer, and gap_finder are the exceptions: seo_migrator is
LLM-first (see skills/seo_migrator_skill.py) and genuinely has no fields
without an LLM response; review_synthesizer's wear_contexts/weather_mentions
are LLM-only now too (see skills/review_synthesizer_skill.py), with no
regex fallback; gap_finder's coverage ASSESSMENT is an LLM call now (see
skills/gap_finder_skill.py) and makes a SECOND LLM call (suggested_fill
generation) for whatever comes out critical/moderate — so all three get a
canned response instead of None.
"""
import pytest

from graph import nodes as nodes_module
from graph.nodes import (
    seo_migrator_node,
    review_synthesizer_node,
    gap_finder_node,
    schema_synthesis_node,
)

_STUBBED_SEO_LLM_OUTPUT = {
    "name": "TrailCo Ridgeline Waterproof Jacket - Forest Green",
    "description": "Lightweight waterproof hiking jacket with sealed seams and adjustable hood.",
    "category": "outerwear/jackets",
    "material": "recycled polyester",
    "color": "Forest Green",
    "confidence": 0.9,
}

_STUBBED_REVIEW_LLM_OUTPUT = {
    "sizing_guidance_text": "Runs 0.5 sizes large. Consider sizing down if between sizes.",
    "comfort_score": 4.2,
    "durability_mentions": 1,
    "durability_summary": "One reviewer noted a cuff quality concern.",
    "flagged_claims": [],
    "wear_contexts": ["hiking", "commuting"],
    "weather_mentions": ["rain", "wind"],
    "praise_themes": ["packability"],
    "concern_themes": ["cuff durability"],
}

# TEST-001: weather/occasion/durability covered per the review data above;
# care_instructions is a genuine gap (nothing in P1 data addresses it).
_STUBBED_COVERAGE_LLM_OUTPUT = [
    {"intent": "weather_suitability", "status": "covered"},
    {"intent": "occasion_context", "status": "covered"},
    {"intent": "body_type_fit", "status": "gap"},
    {"intent": "care_instructions", "status": "gap"},
    {"intent": "styling_suggestions", "status": "gap"},
    {"intent": "durability_longevity", "status": "covered"},
    {"intent": "price_value", "status": "gap"},
    {"intent": "seasonal_relevance", "status": "covered"},
    {"intent": "activity_context", "status": "covered"},
    {"intent": "comparison_context", "status": "gap"},
]

_STUBBED_FILL_LLM_OUTPUT = [
    {"gap_type": "care_instructions", "suggested_fill": None},
]


def _stub_call_llm(prompt):
    """Each node's build_llm_context() prompt is routed by a substring
    unique to it: seo_migrator's is the only one that mentions raw HTML
    directly, review_synthesizer's is the only one with PRE-CALCULATED
    METRICS, gap_finder's coverage-assessment prompt is the only one listing
    all 10 intents (INTENTS:), and its second, fill-generation prompt is the
    only one with GAPS TO FILL. _STUBBED_COVERAGE_LLM_OUTPUT is specifically
    TEST-001's canned assessment (it hinges on real P1 data, identified here
    by "Ridgeline" — TEST-001's product name — actually appearing in the P1
    OUTPUTS section) — TEST-005's coverage prompt (empty P1 data) falls
    through to None instead, so postprocess()'s conservative
    default-everything-to-gap path is what's actually exercised for it,
    same as a real LLM call finding nothing to assess. Every other node's
    prompt still gets None, same as before."""
    if prompt and "RAW HTML:" in prompt:
        return _STUBBED_SEO_LLM_OUTPUT
    if prompt and "PRE-CALCULATED METRICS" in prompt:
        return _STUBBED_REVIEW_LLM_OUTPUT
    if prompt and "INTENTS:" in prompt and "Ridgeline" in prompt:
        return _STUBBED_COVERAGE_LLM_OUTPUT
    if prompt and "GAPS TO FILL:" in prompt:
        return _STUBBED_FILL_LLM_OUTPUT
    return None


@pytest.fixture(autouse=True)
def stub_call_llm(monkeypatch):
    monkeypatch.setattr(nodes_module, "call_llm", _stub_call_llm)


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
    """TEST-001: structured output must come entirely from the skill layer —
    except seo_migrator, which is LLM-first by design (see
    skills/seo_migrator_skill.py) and gets its fields from the stubbed
    _STUBBED_SEO_LLM_OUTPUT above rather than from code."""

    def test_seo_migrator_extracts_fields_from_stubbed_llm(self, get_product):
        product = get_product("TEST-001")
        state = build_initial_state(product)

        migrated = seo_migrator_node(state)["migrated_fields"]

        assert "Ridgeline" in migrated["title"]
        assert migrated["category"] == "outerwear/jackets"
        assert migrated["material"] is not None and "polyester" in migrated["material"]
        assert migrated["color"] == "Forest Green"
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
        # wear_contexts/weather_mentions are LLM-only now — populated here
        # via _STUBBED_REVIEW_LLM_OUTPUT, not code.
        assert "hiking" in insights["wear_contexts"]
        assert "rain" in insights["weather_mentions"] or "wind" in insights["weather_mentions"]

        # LLM-authored prose fields come from the stub too.
        assert insights["comfort_score"] == 4.2
        assert insights["durability_mentions"] == 1
        assert insights["sizing_guidance_text"]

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
        # _STUBBED_FILL_LLM_OUTPUT deliberately returns suggested_fill=None
        # for care_instructions — confirms the fill call's result actually
        # flows through apply_fill_suggestions() rather than being ignored.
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
        assert insights["wear_contexts"] == []
        assert insights["weather_mentions"] == []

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
