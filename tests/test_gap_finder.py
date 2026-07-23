"""
Gap Finder tests — skills/gap_finder_skill.py + graph/nodes.py::gap_finder_node.

Coverage ASSESSMENT (covered/gap/weakly_covered per intent) is an LLM call
now — see the skill's module docstring — so preprocess() no longer produces
a gap list on its own; postprocess() applies code's severity rules to a
coverage assessment it's handed. Tests that need a specific gap outcome pass
a canned coverage-assessment llm_output directly (the same approach used for
every other LLM-enrichment step in this codebase); tests exercising the real
node monkeypatch call_llm to distinguish the two round trips it now makes
(coverage assessment, then suggested_fill generation) by prompt content.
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


def _is_coverage_prompt(prompt) -> bool:
    """The coverage-assessment prompt is the only one of gap_finder's two
    prompts that lists all 10 intents up front."""
    return bool(prompt) and "INTENTS:" in prompt


class TestPreprocessCollectsInputsOnly:
    """preprocess() does no coverage reasoning at all now — it just gathers
    P1 outputs and the intent list for the LLM to assess."""

    def test_preprocess_always_needs_llm(self, get_product):
        product = get_product("TEST-001")
        state = _run_phase1(product)
        skill = GapFinderSkill()

        preprocessed = skill.preprocess(
            state["migrated_fields"], state["review_insights"], state["multimodal_tags"],
            product["raw_product_description"],
        )

        assert preprocessed["needs_llm"] is True
        assert preprocessed["p1_outputs"]["migrated_fields"] == state["migrated_fields"]
        assert preprocessed["p1_outputs"]["review_insights"] == state["review_insights"]
        assert preprocessed["p1_outputs"]["multimodal_tags"] == state["multimodal_tags"]
        assert set(preprocessed["intent_list"]) == {
            "weather_suitability", "occasion_context", "body_type_fit", "care_instructions",
            "styling_suggestions", "durability_longevity", "price_value", "seasonal_relevance",
            "activity_context", "comparison_context",
        }

    def test_preprocess_handles_missing_p1_outputs_no_crash(self):
        skill = GapFinderSkill()
        preprocessed = skill.preprocess(None, None, None, "")

        assert preprocessed["needs_llm"] is True
        assert preprocessed["p1_outputs"] == {
            "migrated_fields": {}, "review_insights": {}, "multimodal_tags": [],
        }


class TestPostprocessAppliesSeverityRulesToCoverageAssessment:
    def test_test001_flags_care_instructions_not_weather(self, get_product):
        """TEST-001: a canned coverage assessment says weather_suitability
        is covered (the LLM understood "DWR coating" implies rain
        protection, per the module docstring) and care_instructions is a
        gap (nothing in P1 data addresses it) — code applies
        care_instructions' checklist severity ("critical")."""
        product = get_product("TEST-001")
        state = _run_phase1(product)
        skill = GapFinderSkill()

        preprocessed = skill.preprocess(
            state["migrated_fields"], state["review_insights"], state["multimodal_tags"],
            product["raw_product_description"],
        )
        coverage_assessment = [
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

        gaps = skill.postprocess(preprocessed, coverage_assessment)
        gap_types = {g["gap_type"] for g in gaps}

        assert "care_instructions" in gap_types
        assert "weather_suitability" not in gap_types
        assert "weather_suitability" in preprocessed["covered_intents"]
        care_gap = next(g for g in gaps if g["gap_type"] == "care_instructions")
        assert care_gap["severity"] == "critical"

    def test_test005_all_ten_intents_flagged_as_gaps_without_a_coverage_assessment(self, get_product):
        """TEST-005: every P1 output is empty AND (as in the real pipeline
        when nothing has been assessed yet) no coverage assessment is
        available — postprocess() conservatively defaults every intent to
        'gap' at its checklist severity rather than guessing any covered."""
        product = get_product("TEST-005")
        state = _run_phase1(product)
        skill = GapFinderSkill()

        preprocessed = skill.preprocess(
            state["migrated_fields"], state["review_insights"], state["multimodal_tags"],
            product["raw_product_description"],
        )
        gaps = skill.postprocess(preprocessed, None)

        assert len(gaps) == 10
        assert preprocessed["covered_intents"] == []
        assert preprocessed["coverage_summary"]["gaps_found"] == 10

    def test_weakly_covered_becomes_nice_to_have_but_stays_in_covered_intents(self):
        """weakly_covered overrides the checklist's own severity_if_missing
        down to nice_to_have (per spec) — it's real signal, just thin — and
        still counts as covered for coverage_summary purposes."""
        skill = GapFinderSkill()
        preprocessed = skill.preprocess({}, {}, [], "")
        coverage_assessment = [{"intent": "care_instructions", "status": "weakly_covered"}]

        gaps = skill.postprocess(preprocessed, coverage_assessment)

        care_gap = next(g for g in gaps if g["gap_type"] == "care_instructions")
        assert care_gap["severity"] == "nice_to_have"  # not care_instructions' own "critical"
        assert care_gap["already_covered_by"] is not None
        assert "care_instructions" in preprocessed["covered_intents"]

    def test_unrecognized_intent_or_status_in_llm_output_is_ignored(self):
        """A hallucinated intent name or invalid status string must not
        crash or silently mark a real intent covered — it's dropped, and
        the real intent it might have meant to refer to still defaults to
        'gap' like any other unassessed intent."""
        skill = GapFinderSkill()
        preprocessed = skill.preprocess({}, {}, [], "")
        coverage_assessment = [
            {"intent": "totally_invented_intent", "status": "covered"},
            {"intent": "care_instructions", "status": "not_a_real_status"},
        ]

        gaps = skill.postprocess(preprocessed, coverage_assessment)

        assert len(gaps) == 10
        care_gap = next(g for g in gaps if g["gap_type"] == "care_instructions")
        assert care_gap["severity"] == "critical"  # defaulted to 'gap' -> checklist severity


class TestBuildLlmContext:
    def test_coverage_prompt_lists_all_ten_intents(self, get_product):
        product = get_product("TEST-001")
        state = _run_phase1(product)
        skill = GapFinderSkill()

        preprocessed = skill.preprocess(
            state["migrated_fields"], state["review_insights"], state["multimodal_tags"],
            product["raw_product_description"],
        )
        prompt = skill.build_llm_context(preprocessed, "taxonomy context", "memory context")

        assert prompt is not None
        assert "body_type_fit" in prompt
        assert "care_instructions" in prompt
        assert "COVERED" in prompt and "GAP" in prompt


class TestBuildFillContext:
    def test_only_includes_critical_and_moderate_gaps(self):
        skill = GapFinderSkill()
        gaps = [
            {"gap_type": "care_instructions", "description": "d", "severity": "critical", "suggested_fill": None, "already_covered_by": None},
            {"gap_type": "styling_suggestions", "description": "d", "severity": "nice_to_have", "suggested_fill": None, "already_covered_by": None},
        ]

        prompt = skill.build_fill_context(gaps, "taxonomy context", "memory context", "")

        assert prompt is not None
        assert "care_instructions" in prompt
        assert "styling_suggestions" not in prompt

    def test_returns_none_when_no_critical_or_moderate_gaps(self):
        skill = GapFinderSkill()
        gaps = [
            {"gap_type": "styling_suggestions", "description": "d", "severity": "nice_to_have", "suggested_fill": None, "already_covered_by": None},
        ]

        assert skill.build_fill_context(gaps, "taxonomy context", "memory context", "") is None


class TestApplyFillSuggestions:
    def test_merges_fills_by_gap_type(self):
        skill = GapFinderSkill()
        gaps = [
            {"gap_type": "care_instructions", "description": "d", "severity": "critical", "suggested_fill": None, "already_covered_by": None},
        ]
        llm_output = [
            {"gap_type": "care_instructions", "suggested_fill": "Machine wash cold."},
            {"gap_type": "totally_invented_intent", "suggested_fill": "should be ignored"},
        ]

        result = skill.apply_fill_suggestions(gaps, llm_output)

        assert len(result) == 1
        assert result[0]["gap_type"] == "care_instructions"
        assert result[0]["suggested_fill"] == "Machine wash cold."

    def test_non_list_llm_output_leaves_gaps_unfilled(self):
        """call_llm() can hand back a raw string when the response wasn't
        valid JSON — must degrade to 'no fills applied', not crash."""
        skill = GapFinderSkill()
        gaps = [
            {"gap_type": "care_instructions", "description": "d", "severity": "critical", "suggested_fill": None, "already_covered_by": None},
        ]

        result = skill.apply_fill_suggestions(gaps, "not valid json, just text")

        assert result[0]["suggested_fill"] is None


class TestNodeMakesTwoLlmRoundTrips:
    def test_coverage_assessment_then_fill_generation(self, get_product, monkeypatch):
        """TEST-001 has a critical gap (care_instructions) once coverage is
        assessed -> the node must make a coverage-assessment call AND a
        separate suggested_fill call for it."""
        product = get_product("TEST-001")
        state = _run_phase1(product)

        calls = []

        def _mock_llm(prompt):
            calls.append(prompt)
            if _is_coverage_prompt(prompt):
                return [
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
            return [{"gap_type": "care_instructions", "suggested_fill": "Hand wash cold, hang dry."}]

        monkeypatch.setattr(nodes_module, "call_llm", _mock_llm)

        result = gap_finder_node(state)["semantic_gaps"]

        assert len(calls) == 2
        assert _is_coverage_prompt(calls[0])
        assert not _is_coverage_prompt(calls[1])
        care_gap = next(g for g in result if g["gap_type"] == "care_instructions")
        assert care_gap["severity"] == "critical"
        assert care_gap["suggested_fill"] == "Hand wash cold, hang dry."
        assert not any(g["gap_type"] == "weather_suitability" for g in result)

    def test_node_skips_fill_call_when_only_nice_to_have_gaps(self, get_product, monkeypatch):
        """Every intent covered except one nice_to_have gap -> no
        critical/moderate gaps -> the second (fill) LLM call must never
        fire, matching build_fill_context()'s own None-return contract."""
        product = get_product("TEST-001")
        state = _run_phase1(product)

        calls = []

        def _mock_llm(prompt):
            calls.append(prompt)
            return [
                {"intent": key, "status": "covered"}
                for key in (
                    "weather_suitability", "occasion_context", "body_type_fit", "care_instructions",
                    "durability_longevity", "price_value", "seasonal_relevance",
                    "activity_context", "comparison_context",
                )
            ] + [{"intent": "styling_suggestions", "status": "gap"}]

        monkeypatch.setattr(nodes_module, "call_llm", _mock_llm)

        result = gap_finder_node(state)["semantic_gaps"]

        assert len(calls) == 1  # only the coverage call — no critical/moderate gaps to fill
        assert len(result) == 1
        assert result[0]["gap_type"] == "styling_suggestions"
        assert result[0]["severity"] == "nice_to_have"
