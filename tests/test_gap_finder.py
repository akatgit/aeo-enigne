"""
Gap Finder tests — skills/gap_finder_skill.py + graph/nodes.py::gap_finder_node.

Every gap-list assertion here comes from skill.preprocess() called directly
(or through the node with call_llm never actually returning anything useful
in this environment) — the gap list is decided entirely before any LLM call,
which is the whole point of this skill.
"""
from skills import GapFinderSkill
from graph import nodes as nodes_module
from graph.nodes import (
    seo_migrator_node,
    review_synthesizer_node,
    multimodal_tagger_node,
    gap_finder_node,
)


def _run_phase1(product: dict) -> dict:
    state = {
        "raw_seo_meta": product.get("raw_seo_meta", ""),
        "raw_reviews": product.get("raw_reviews"),
        "raw_design_copy": product.get("raw_design_copy"),
        "raw_product_description": product.get("raw_product_description", ""),
    }
    state.update(seo_migrator_node(state))
    state.update(review_synthesizer_node(state))
    state.update(multimodal_tagger_node(state))
    return state


class TestGapListDecidedByCodeBeforeAnyLLM:
    def test_test001_flags_care_instructions_not_weather(self, get_product):
        """V-005: TEST-001 — care_instructions IS a gap (no care data anywhere
        in Phase 1 output); weather_suitability is NOT a gap (reviews already
        populated weather_mentions)."""
        product = get_product("TEST-001")
        state = _run_phase1(product)
        skill = GapFinderSkill()

        preprocessed = skill.preprocess(
            state["migrated_fields"], state["review_insights"], state["multimodal_tags"],
            product["raw_product_description"],
        )
        gap_types = {g["gap_type"] for g in preprocessed["gaps"]}

        assert "care_instructions" in gap_types
        assert "weather_suitability" not in gap_types
        assert "weather_suitability" in preprocessed["covered_intents"]

    def test_test005_all_ten_intents_flagged_as_gaps(self, get_product):
        """V-005: TEST-005 — every Phase 1 output is empty, so all 10
        conversational intents are flagged."""
        product = get_product("TEST-005")
        state = _run_phase1(product)
        skill = GapFinderSkill()

        preprocessed = skill.preprocess(
            state["migrated_fields"], state["review_insights"], state["multimodal_tags"],
            product["raw_product_description"],
        )

        assert preprocessed["coverage_summary"]["gaps_found"] == 10
        assert preprocessed["covered_intents"] == []

    def test_test008_rich_copy_with_tags_present_has_fewer_gaps_than_empty_product(self, get_product):
        """No real LLM is configured in this environment, so
        multimodal_tagger_node's actual output is [] regardless of how rich
        TEST-008's design copy is (postprocess() can't assign confidence
        scores without an LLM response — see tests/test_multimodal_tagger.py).
        To demonstrate what gap_finder does with the tags TEST-008's copy
        *would* produce from a real LLM, this substitutes a plausible
        non-empty tag list — matching the mocked response already validated
        in test_multimodal_tagger.py's V-013 test — for the empty one."""
        product = get_product("TEST-008")
        state = _run_phase1(product)
        skill = GapFinderSkill()

        preprocessed_no_tags = skill.preprocess(
            state["migrated_fields"], state["review_insights"], [],
            product["raw_product_description"],
        )
        preprocessed_with_tags = skill.preprocess(
            state["migrated_fields"], state["review_insights"],
            [{"label": "structured", "category": "aesthetic_movement"}],
            product["raw_product_description"],
        )

        gaps_no_tags = preprocessed_no_tags["coverage_summary"]["gaps_found"]
        gaps_with_tags = preprocessed_with_tags["coverage_summary"]["gaps_found"]

        # Any non-empty tag list resolves styling_suggestions (the _any_tag check).
        assert gaps_with_tags < gaps_no_tags
        assert "styling_suggestions" not in {g["gap_type"] for g in preprocessed_with_tags["gaps"]}

        # The real directional claim: rich/populated product data flags far
        # fewer gaps than TEST-005's fully-empty product (10/10).
        empty_product = get_product("TEST-005")
        empty_state = _run_phase1(empty_product)
        empty_preprocessed = skill.preprocess(
            empty_state["migrated_fields"], empty_state["review_insights"], empty_state["multimodal_tags"],
            empty_product["raw_product_description"],
        )
        assert gaps_with_tags < empty_preprocessed["coverage_summary"]["gaps_found"]


class TestNeedsLlmMatchesWhatBuildLlmContextActuallyFills:
    def test_needs_llm_true_when_only_a_moderate_gap_remains(self):
        """Regression test for a real bug: needs_llm used to check for
        critical gaps only, but build_llm_context fills critical AND
        moderate gaps. A product with zero critical gaps but a moderate one
        (body_type_fit is *always* a gap - satisfied_by is deliberately
        empty, see gap_finder_skill.py) must still trigger the LLM call,
        or that moderate gap's suggested_fill would never get generated."""
        migrated = {"care_instructions": "Machine wash cold, hang dry", "material": "recycled nylon with DWR coating"}
        reviews = {
            "weather_mentions": ["rain"], "wear_contexts": ["hiking"],
            "durability_mentions": 3, "sizing_fit": {"direction": "true_to_size"},
        }
        tags = [{"label": "minimalist", "category": "aesthetic_movement"}]

        skill = GapFinderSkill()
        preprocessed = skill.preprocess(migrated, reviews, tags, "")
        severities = {g["severity"] for g in preprocessed["gaps"]}

        assert "critical" not in severities
        assert "moderate" in severities  # body_type_fit
        assert preprocessed["needs_llm"] is True

    def test_best_case_coverage_still_leaves_the_permanent_gaps(self):
        """Every satisfiable intent resolved (only body_type_fit, price_value,
        comparison_context are genuine gaps — all three have satisfied_by=[]
        and can never be resolved by any current data source). needs_llm is
        still True here because body_type_fit is moderate, not critical.

        weather_mentions/wear_contexts are single-item lists here — real
        coverage, but thin enough that the gap_finder safety net (see
        skills/gap_finder_skill.py's _thin_coverage_note) downgrades
        weather_suitability/occasion_context/seasonal_relevance/
        activity_context from silently "covered" to nice_to_have gap
        entries with already_covered_by explaining why, rather than
        disappearing entirely — so they show up here as suggestions to
        strengthen, not as hard gaps."""
        migrated = {"care_instructions": "Machine wash cold"}
        reviews = {
            "weather_mentions": ["rain"], "wear_contexts": ["hiking"],
            "durability_mentions": 2, "sizing_fit": {"direction": "true_to_size"},
        }
        tags = [{"label": "minimalist", "category": "aesthetic_movement"}]

        skill = GapFinderSkill()
        preprocessed = skill.preprocess(migrated, reviews, tags, "")

        gaps_by_type = {g["gap_type"]: g for g in preprocessed["gaps"]}
        hard_gaps = {"body_type_fit", "price_value", "comparison_context"}
        thin_gaps = {"weather_suitability", "occasion_context", "seasonal_relevance", "activity_context"}
        assert set(gaps_by_type) == hard_gaps | thin_gaps
        for gap_type in hard_gaps:
            assert gaps_by_type[gap_type]["already_covered_by"] is None
        for gap_type in thin_gaps:
            assert gaps_by_type[gap_type]["severity"] == "nice_to_have"
            assert gaps_by_type[gap_type]["already_covered_by"] is not None
            # Still genuinely covered — not a hard gap the LLM should try to fill.
            assert gap_type in preprocessed["covered_intents"]
        assert preprocessed["needs_llm"] is True  # moderate (body_type_fit) present


class TestLLMOnlyFillsTextNeverDecidesGaps:
    def test_build_llm_context_includes_moderate_gaps_not_just_critical(self):
        migrated = {"care_instructions": "Machine wash cold, hang dry", "material": "recycled nylon with DWR coating"}
        reviews = {
            "weather_mentions": ["rain"], "wear_contexts": ["hiking"],
            "durability_mentions": 3, "sizing_fit": {"direction": "true_to_size"},
        }
        tags = [{"label": "minimalist", "category": "aesthetic_movement"}]

        skill = GapFinderSkill()
        preprocessed = skill.preprocess(migrated, reviews, tags, "")
        prompt = skill.build_llm_context(preprocessed, "taxonomy context", "memory context", "")

        assert prompt is not None
        assert "body_type_fit" in prompt

    def test_postprocess_ignores_invented_gap_types_from_llm(self):
        """If the LLM response includes a gap_type code never flagged, it
        must have zero effect — postprocess() only updates suggested_fill
        for gap_types already present in preprocessed['gaps']."""
        skill = GapFinderSkill()
        preprocessed = {
            "gaps": [
                {"gap_type": "care_instructions", "description": "d", "severity": "critical", "suggested_fill": None, "already_covered_by": None},
            ],
        }
        llm_output = [
            {"gap_type": "care_instructions", "suggested_fill": "Machine wash cold."},
            {"gap_type": "totally_invented_intent", "suggested_fill": "should be ignored"},
        ]

        result = skill.postprocess(preprocessed, llm_output)

        assert len(result) == 1
        assert result[0]["gap_type"] == "care_instructions"
        assert result[0]["suggested_fill"] == "Machine wash cold."

    def test_node_only_calls_llm_when_needs_llm_true(self, get_product, monkeypatch):
        """TEST-001 has a critical gap (care_instructions) -> needs_llm True
        -> the node must actually attempt an LLM call."""
        product = get_product("TEST-001")
        state = _run_phase1(product)

        called = {"count": 0}

        def _mock_llm(prompt):
            called["count"] += 1
            return [{"gap_type": "care_instructions", "suggested_fill": "Hand wash cold, hang dry."}]

        monkeypatch.setattr(nodes_module, "call_llm", _mock_llm)

        result = gap_finder_node(state)["semantic_gaps"]

        assert called["count"] == 1
        care_gap = next(g for g in result if g["gap_type"] == "care_instructions")
        assert care_gap["suggested_fill"] == "Hand wash cold, hang dry."
