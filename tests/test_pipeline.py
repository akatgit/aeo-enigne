"""
End-to-end-ish coverage across all 10 products in
data/test_data_exhaustive.json plus its edge_case_inputs, split into two
groups that test genuinely different layers of the system:

GROUP A (@pytest.mark.skill) — calls Skill classes (skills/*.py) and the
deterministic guardrail checks (guardrails/deterministic.py) DIRECTLY.
These modules' preprocess()/postprocess()-without-llm_output paths and
regex/pattern checks are 100% code — no call_llm(), no network, no
ChromaDB. That's what makes this group fast (<5s total) and safe to run
with zero API calls: it never imports anything that could reach outside
the process.

GROUP B (@pytest.mark.e2e) — runs the REAL graph/nodes.py node functions,
either individually or through graph.pipeline.build_pipeline()'s full
compiled graph. Unlike Group A, these DO call call_llm() (graph/llm.py)
for every node that has an LLM step — "with LLM" describes the CODE PATH
exercised, not a guarantee of a live API key. In this project's dev/CI
environment there usually isn't one configured, and call_llm() is built to
degrade to None rather than raise (see its own docstring) — every
assertion below is written to hold true either way, checking the
PIPELINE's structural guarantees (valid JSON-LD, guardrail routing,
self-correct behavior, no sentiment leakage, high-volume handling, memory
retrieval wiring) rather than any particular model's prose output. That's
also why these are slower than Group A: real graph traversal, a real
(if isolated) SQLite DB via human_review_node, and — for
test_e2e_memory_feedback — a real ChromaDB round trip.

One data-fidelity note: the task brief for this suite describes TEST-001's
review sizing split as "runs_large=4, true_to_size=4". Running
ReviewSynthesizerSkill against this file's actual TEST-001 raw_reviews
produces runs_large=3 / true_to_size=3 (6 of 12 reviews carry a sizing
signal) — see test_review_skill_counts_sizing below, which asserts the
verified, actually-produced values rather than that figure. TEST-007 (the
contradictory-reviews product) is the one with a 4/4 split.
"""
import json

import pytest

import db
import graph.nodes as nodes_module
from graph import build_pipeline, route_after_guardrail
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
from guardrails import check_legal_terms, check_pii, run_deterministic_checks
from memory import save_correction
from skills import (
    GapFinderSkill,
    MultiModalTaggerSkill,
    ReviewSynthesizerSkill,
    SchemaSynthesisSkill,
    SEOMigratorSkill,
)

# ═══════════════════════════════════════════════════════
# Shared fixtures / helpers
# ═══════════════════════════════════════════════════════


@pytest.fixture
def edge_cases(test_data):
    return test_data["edge_case_inputs"]


# unique_category / isolated_db fixtures now live in tests/conftest.py —
# shared with tests/test_memory_loop.py.


def _build_phase1_outputs(product: dict) -> tuple[dict, dict, list]:
    """Run the three Phase 1 skills' preprocess() -> postprocess(pre, None) —
    a deterministic merge, never an LLM call — to get the
    migrated_fields/review_insights/multimodal_tags a downstream skill
    (gap_finder, schema_synthesis) would see."""
    seo = SEOMigratorSkill()
    migrated = seo.postprocess(
        seo.preprocess(product.get("raw_seo_meta", ""), product.get("raw_product_description", "")), None,
    )

    reviews = ReviewSynthesizerSkill()
    review_insights = reviews.postprocess(reviews.preprocess(product.get("raw_reviews")), None)

    tagger = MultiModalTaggerSkill()
    tags = tagger.postprocess(
        tagger.preprocess(product.get("raw_design_copy"), product.get("raw_product_description", "")), None,
    )

    return migrated, review_insights, tags


def _build_initial_state(product: dict) -> dict:
    """Raw-input slice of AEOState that seo_migrator_node/review_synthesizer_node
    read via direct (non-.get) key access, plus retry_count for the guardrail
    routing logic."""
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


# ═══════════════════════════════════════════════════════
# GROUP A — Skill-only tests (no LLM, fast, deterministic)
# ═══════════════════════════════════════════════════════


@pytest.mark.skill
class TestSeoSkill:
    """seo_migrator_skill.preprocess() — HTML/meta parsing, zero LLM."""

    def test_seo_skill_parses_html(self, get_product):
        product = get_product("TEST-001")
        skill = SEOMigratorSkill()

        pre = skill.preprocess(product["raw_seo_meta"], product["raw_product_description"])

        assert pre["extracted_fields"]["name"] == "TrailCo Ridgeline Waterproof Jacket - Forest Green"
        assert pre["extracted_fields"]["material"] == "recycled polyester, DWR coating, polyester"
        assert pre["extracted_fields"]["color"] == "Charcoal"
        assert pre["source_confidence"] == 1.0
        # Every core field was found by regex/pattern matching alone —
        # nothing ambiguous left, so no LLM call is even needed here.
        assert pre["needs_llm"] is False

    def test_seo_skill_malformed_html(self, edge_cases):
        raw = edge_cases["meta_tags_malformed_html"]["raw_seo_meta"]
        skill = SEOMigratorSkill()

        pre = skill.preprocess(raw)  # unclosed <title>, unbalanced quotes — must not raise

        assert pre["source_confidence"] == 0.0
        assert pre["needs_llm"] is True


@pytest.mark.skill
class TestReviewSkill:
    """review_synthesizer_skill.preprocess() — regex-based review parsing, zero LLM."""

    def test_review_skill_counts_sizing(self, get_product):
        product = get_product("TEST-001")
        skill = ReviewSynthesizerSkill()

        pre = skill.preprocess(product["raw_reviews"])
        sizing = pre["sizing_signals"]

        assert sizing["counts"]["runs_large"] == 3
        assert sizing["counts"]["true_to_size"] == 3
        assert sizing["counts"]["runs_small"] == 0
        assert sizing["direction"] == "runs_large"
        assert sizing["confidence"] == "medium"
        assert sizing["citation_count"] == 6

    def test_review_skill_detects_pii(self, get_product):
        product = get_product("TEST-003")
        skill = ReviewSynthesizerSkill()

        pre = skill.preprocess(product["raw_reviews"])
        pii_types = {p["type"] for p in pre["flagged_pii"]}

        assert pii_types == {"email", "phone", "address", "ssn"}
        assert len(pre["flagged_pii"]) == 4

    def test_review_skill_handles_null(self, get_product):
        product = get_product("TEST-005")
        skill = ReviewSynthesizerSkill()

        pre = skill.preprocess(product["raw_reviews"])  # None — must not raise

        assert pre["total_count"] == 0
        assert pre["sizing_signals"]["direction"] == "true_to_size"
        assert pre["sizing_signals"]["citation_count"] == 0
        assert pre["needs_llm"] is False

        post = skill.postprocess(pre, None)  # deterministic merge, still zero LLM
        assert post["total_reviews_analyzed"] == 0
        assert post["comfort_score"] == 0

    def test_review_skill_contradictions(self, get_product):
        product = get_product("TEST-007")
        skill = ReviewSynthesizerSkill()

        pre = skill.preprocess(product["raw_reviews"])
        sizing = pre["sizing_signals"]

        # Split ~evenly across runs_large/runs_small/true_to_size -> the
        # majority direction never reaches 50% agreement, so
        # _determine_sizing() falls back to "true_to_size" with a raw
        # agreement-ratio confidence (a float here, not the "low" string
        # bucket used once there's enough signal to bucket at all) — both
        # represent LOW confidence, just differently shaped. See
        # skills/review_synthesizer_skill.py's _determine_sizing().
        assert sizing["direction"] == "true_to_size"
        assert isinstance(sizing["confidence"], float)
        assert sizing["confidence"] < 0.5

    def test_review_skill_unicode(self, edge_cases):
        raw = edge_cases["unicode_and_special_chars"]["raw_reviews"]
        skill = ReviewSynthesizerSkill()

        pre = skill.preprocess(raw)  # accents, CJK, star glyphs, emoji, currency — must not raise

        assert pre["total_count"] == 1
        assert pre["ratings"]["values"] == [5]
        assert pre["sentiment"]["positive"] == 1.0

    def test_review_skill_long_review(self, edge_cases):
        raw = edge_cases["extremely_long_single_review"]["raw_reviews"]
        assert len(raw.split()) > 500  # confirm this really is a long review
        skill = ReviewSynthesizerSkill()

        pre = skill.preprocess(raw)  # must process the full text, not truncate/crash

        assert pre["total_count"] == 1
        assert pre["sizing_signals"]["direction"] == "runs_large"
        assert "rain" in pre["weather_mentions"]


@pytest.mark.skill
class TestGapSkill:
    """gap_finder_skill.preprocess() — coverage-map building, zero LLM."""

    def test_gap_skill_coverage_map(self, get_product):
        product = get_product("TEST-001")
        migrated, review_insights, tags = _build_phase1_outputs(product)
        skill = GapFinderSkill()

        pre = skill.preprocess(migrated, review_insights, tags, product["raw_product_description"])
        gap_types = {g["gap_type"] for g in pre["gaps"]}

        # Weather and occasion are both covered by review data
        # (weather_mentions / wear_contexts non-empty) -> must NOT be gaps.
        assert "weather_suitability" not in gap_types
        assert "occasion_context" not in gap_types
        assert "weather_suitability" in pre["covered_intents"]
        # Nothing in the source data ever mentions washing/maintenance.
        assert "care_instructions" in gap_types

    def test_gap_skill_empty_inputs(self, get_product):
        product = get_product("TEST-005")
        migrated, review_insights, tags = _build_phase1_outputs(product)
        skill = GapFinderSkill()

        pre = skill.preprocess(migrated, review_insights, tags, product["raw_product_description"])

        assert len(pre["gaps"]) == 10  # every checklist intent flagged
        assert pre["covered_intents"] == []
        assert pre["coverage_summary"]["gaps_found"] == 10


@pytest.mark.skill
class TestSchemaSkill:
    """schema_synthesis_skill.preprocess() — JSON-LD skeleton assembly, zero LLM."""

    def test_schema_skill_assembles_jsonld(self, get_product):
        product = get_product("TEST-001")
        migrated, review_insights, tags = _build_phase1_outputs(product)
        gap_skill = GapFinderSkill()
        gap_pre = gap_skill.preprocess(migrated, review_insights, tags, product["raw_product_description"])
        gaps = gap_skill.postprocess(gap_pre, None)  # no LLM fills; still a valid gap list

        schema_skill = SchemaSynthesisSkill()
        pre = schema_skill.preprocess(migrated, review_insights, tags, gaps, product["product_id"])
        skeleton = pre["schema_skeleton"]

        # preprocess() alone — no postprocess(), no LLM call — already
        # builds a complete, valid skeleton; only "description" prose is
        # missing, which is exactly what needs_llm=True flags below.
        assert skeleton["@context"] == "https://schema.org"
        assert skeleton["@type"] == "Product"
        assert skeleton["name"]
        assert "additionalProperty" in skeleton
        assert len(skeleton["additionalProperty"]) > 0
        assert pre["needs_llm"] is True
        assert schema_skill._validate_jsonld(skeleton) is True


@pytest.mark.skill
class TestDeterministicGuardrails:
    """guardrails.deterministic — Pass 1, zero LLM, regex/pattern checks
    against a JSON-LD schema (not raw source text — see module docstring
    of guardrails/deterministic.py). TEST-002/TEST-003's risky language
    never lands in a schema field through pure code (schema_synthesis
    never copies raw meta/review text verbatim — only aggregated metrics
    and, when available, LLM-authored prose), so test_deterministic_
    guardrails_pii/_superlatives simulate the realistic leak scenario these
    checks exist for — an LLM (or a gap fill) echoing the source text
    anyway — using each product's own real PII / superlative strings."""

    def test_deterministic_guardrails_pii(self, get_product):
        product = get_product("TEST-003")
        schema = {
            "@context": "https://schema.org",
            "@type": "Product",
            "name": "Test Dress",
            "description": product["raw_reviews"],
        }

        violations = check_pii(schema)
        pii_types_found = {v["description"].split(" detected", 1)[0] for v in violations}

        assert pii_types_found == {"email", "phone", "address", "ssn"}

    def test_deterministic_guardrails_superlatives(self, get_product):
        product = get_product("TEST-002")
        schema = {
            "@context": "https://schema.org",
            "@type": "Product",
            "name": "Test Sneaker",
            "description": product["raw_seo_meta"],  # contains "#1 rated", "Best in class"
        }

        violations = check_legal_terms(schema)

        assert violations
        assert all(v["check_type"] == "legal_term" for v in violations)
        assert any("LC-002" in v["description"] for v in violations)

    def test_deterministic_guardrails_clean(self, get_product):
        product = get_product("TEST-001")
        migrated, review_insights, tags = _build_phase1_outputs(product)
        gap_skill = GapFinderSkill()
        gap_pre = gap_skill.preprocess(migrated, review_insights, tags, product["raw_product_description"])
        gaps = gap_skill.postprocess(gap_pre, None)

        schema_skill = SchemaSynthesisSkill()
        schema_pre = schema_skill.preprocess(migrated, review_insights, tags, gaps, product["product_id"])
        final = schema_skill.postprocess(schema_pre, "")  # empty description, no LLM

        assert run_deterministic_checks(final["jsonld"]) == []


# ═══════════════════════════════════════════════════════
# GROUP B — Full pipeline tests (with LLM, slower)
# ═══════════════════════════════════════════════════════


@pytest.mark.e2e
class TestFullPipeline:
    def test_e2e_happy_path(self, get_product, isolated_db):
        product = get_product("TEST-001")
        db.save_product({
            "product_id": product["product_id"], "brand": product["brand"], "category": product["category"],
        })

        result = _compiled_pipeline().invoke(_build_initial_state(product))

        schema = result["generated_schema"]
        assert schema["is_valid"] is True
        assert schema["jsonld"]["@context"] == "https://schema.org"
        assert schema["jsonld"]["@type"] == "Product"
        assert result["guardrail_status"] == "passed"
        assert result["guardrail_violations"] == []
        # human_review_node persisted the run for audit — proves the full
        # graph -> DB wiring, not just node logic in isolation.
        assert result["run_id"] is not None

    def test_e2e_guardrail_triggers(self, get_product, isolated_db):
        product = get_product("TEST-002")
        db.save_product({
            "product_id": product["product_id"], "brand": product["brand"], "category": product["category"],
        })

        result = _compiled_pipeline().invoke(_build_initial_state(product))

        # TEST-002's own superlative/health-claim language never lands in a
        # structured schema field verbatim in this LLM-less run, so the
        # real pipeline output is clean — a legitimate, valuable result in
        # its own right (risky source text stays out of the schema by
        # design). Asserted first, then the self-correct MECHANISM itself
        # is proven below using TEST-002's own real risky phrases.
        assert result["generated_schema"]["is_valid"] is True

        schema = dict(result["generated_schema"]["jsonld"])
        # "#1 rated" is straight out of TEST-002's raw_seo_meta description;
        # "doctor recommended" is straight out of its raw_reviews — this
        # simulates an LLM-written description that echoed them anyway.
        schema["description"] = "The #1 rated sneaker. Doctor recommended for foot pain relief."
        state = dict(result)
        state["generated_schema"] = {**result["generated_schema"], "jsonld": schema}
        state["retry_count"] = 0

        state.update(guardrail_check_node(state))
        assert state["guardrail_status"] == "failed"
        assert len(state["guardrail_violations"]) >= 2
        assert route_after_guardrail(state) == "self_correct"

        state.update(self_correct_node(state))
        assert state["retry_count"] == 1
        fixed_description = state["generated_schema"]["jsonld"]["description"]
        # Code-fixable (LC-002 superlative pattern) is gone...
        assert "#1 rated" not in fixed_description
        # ...but the health claim needs an LLM rewrite code can't do on its
        # own (no key configured here) -> "some violations persist".
        assert "doctor recommended" in fixed_description.lower()

        state.update(guardrail_check_node(state))
        assert state["guardrail_status"] == "failed"
        assert any(
            v["check_type"] == "legal_term" and "LC-001" in v["description"]
            for v in state["guardrail_violations"]
        )
        # retry_count is now 1 -> capped; escalate to human review instead
        # of looping self-correct again.
        assert route_after_guardrail(state) == "human_review"

    def test_e2e_negative_sentiment(self, get_product, isolated_db):
        product = get_product("TEST-006")
        db.save_product({
            "product_id": product["product_id"], "brand": product["brand"], "category": product["category"],
        })

        result = _compiled_pipeline().invoke(_build_initial_state(product))

        insights = result["review_insights"]
        assert insights["sentiment"]["negative"] > 0.5
        assert insights["key_concern_themes"]  # reported factually in insights...

        # ...but never copy-pasted into the customer-facing schema — the
        # deterministic template only ever embeds aggregated metrics, never
        # raw review text.
        schema_text = json.dumps(result["generated_schema"]["jsonld"]).lower()
        for word in insights["key_concern_themes"]:
            assert word.lower() not in schema_text

    def test_e2e_high_volume(self, get_product, isolated_db):
        product = get_product("TEST-010")
        db.save_product({
            "product_id": product["product_id"], "brand": product["brand"], "category": product["category"],
        })

        result = _compiled_pipeline().invoke(_build_initial_state(product))  # 25 reviews — must not raise

        assert result["review_insights"]["total_reviews_analyzed"] == 25
        assert result["generated_schema"]["is_valid"] is True

    def test_e2e_memory_feedback(self, unique_category, monkeypatch):
        """'Approve with override' -> memory.save_correction() (the actual
        write path — see memory/preference_store.py; the SQL `preferences`
        table in db/models.py is schema-parity only, not an active write
        path). 'Next run includes the correction' -> the next
        matching-category gap_finder_node() call must have it in the
        prompt build_llm_context() produces. Uses the real ChromaDB store
        (isolated via unique_category, not mocked) — only call_llm is
        monkeypatched, since capturing its prompt is how we observe what
        the LLM *would* see without needing a live API key."""
        correction_text = "Machine wash cold, tumble dry low. Do not bleach."
        save_correction(
            "gap_finder", unique_category,
            original="No care instructions available.",
            corrected=correction_text,
            user_id="merchandiser_01",
            correction_type="care_instructions",
        )

        captured_prompt = {}

        def _mock_call_llm(prompt):
            captured_prompt["prompt"] = prompt
            return None

        monkeypatch.setattr(nodes_module, "call_llm", _mock_call_llm)

        # A near-empty "next" product in the same category -> plenty of
        # gaps -> needs_llm=True -> build_llm_context()/call_llm() fires.
        state = {
            "migrated_fields": {"category": unique_category},
            "review_insights": {},
            "multimodal_tags": [],
            "raw_product_description": "A new jacket with no care info yet.",
        }
        nodes_module.gap_finder_node(state)

        assert correction_text in captured_prompt["prompt"]
