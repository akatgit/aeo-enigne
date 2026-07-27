"""
Multi-Modal Tagger tests — skills/multimodal_tagger_skill.py + graph/nodes.py::multimodal_tagger_node.

preprocess() does zero parsing now (see the skill's module docstring) — it
only gates on whether there's design copy OR (as a fallback, when design
copy is empty/absent) a product description to send the LLM at all. Tag
discovery is entirely the LLM's job: it scans the full text itself
(build_llm_context()'s tasks go clause by clause through the whole thing),
so there's no code-computed candidate list to test at the preprocess layer
anymore. TEST-001/TEST-008's *tag counts* are validated with a mocked LLM
response, the same approach used for every other LLM-enrichment step in this
codebase.

One thing worth flagging: TEST-001's _expected_outcomes note in
data/test_data_exhaustive.json lists "technical" as an expected tag, but
"technical" does not appear anywhere in brand_taxonomy.json's approved
vocabulary. Since postprocess() is required to validate every label against
that vocabulary, "technical" would never survive even if an LLM proposed it
— that's the guardrail working as intended, not a bug, so the mocked-response
test below demonstrates exactly that: a mock that includes "technical"
alongside valid tags, showing it gets filtered while the valid ones don't.
"""
import json

from config.paths import TAXONOMY_PATH
from skills import MultiModalTaggerSkill
from graph import nodes as nodes_module
from graph.nodes import multimodal_tagger_node

TAXONOMY = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))


class TestPreprocessGating:
    """preprocess() no longer parses anything — it just decides whether
    there's design copy to hand the LLM, and passes it through untouched."""

    def test_test001_needs_llm_and_passes_copy_through_untouched(self, get_product):
        product = get_product("TEST-001")
        skill = MultiModalTaggerSkill()

        preprocessed = skill.preprocess(product["raw_design_copy"], product["raw_product_description"])

        assert preprocessed["needs_llm"] is True
        assert preprocessed["design_copy"] == product["raw_design_copy"]
        assert preprocessed["product_description"] == product["raw_product_description"]
        assert "candidate_tags" not in preprocessed

    def test_test008_rich_copy_also_needs_llm(self, get_product):
        product = get_product("TEST-008")
        skill = MultiModalTaggerSkill()

        preprocessed = skill.preprocess(product["raw_design_copy"], product["raw_product_description"])

        assert preprocessed["needs_llm"] is True
        assert preprocessed["design_copy"] == product["raw_design_copy"]


class TestEmptyInputsNoCrash:
    def test_test004_empty_design_copy_falls_back_to_description(self, get_product):
        """TEST-004: raw_design_copy is "" but raw_product_description is
        not empty — preprocess() falls back to analyzing the description
        instead of skipping the LLM call entirely (a description alone
        still carries real style/fit signal, and design copy is manual-only
        so it's often just not filled in — see the skill's docstring)."""
        product = get_product("TEST-004")
        skill = MultiModalTaggerSkill()

        preprocessed = skill.preprocess(product["raw_design_copy"], product["raw_product_description"])

        assert preprocessed["needs_llm"] is True
        assert preprocessed["source"] == "inferred_from_description"
        assert preprocessed["design_copy"] == product["raw_product_description"]
        result = skill.postprocess(preprocessed, None)
        assert result == []

    def test_test005_null_design_copy_falls_back_to_description(self, get_product):
        """TEST-005: raw_design_copy is None — same fallback as an empty
        string, not just an empty-string special case."""
        product = get_product("TEST-005")
        skill = MultiModalTaggerSkill()

        preprocessed = skill.preprocess(product["raw_design_copy"], product["raw_product_description"])

        assert preprocessed["needs_llm"] is True
        assert preprocessed["source"] == "inferred_from_description"
        assert preprocessed["design_copy"] == product["raw_product_description"]

    def test_node_handles_missing_design_copy_key_no_crash(self):
        """state.get('raw_design_copy') returns None and
        state.get('raw_product_description', '') returns '' if both keys
        are absent entirely — nothing to fall back to either, must not
        crash."""
        result = multimodal_tagger_node({})
        assert result["multimodal_tags"] == []


class TestBuildLlmContext:
    def test_prompt_has_no_candidate_tags_line(self, get_product):
        """There's no code-computed candidate list anymore — the prompt must
        not reference one."""
        product = get_product("TEST-008")
        skill = MultiModalTaggerSkill()
        preprocessed = skill.preprocess(product["raw_design_copy"], product["raw_product_description"])

        prompt = skill.build_llm_context(preprocessed, "taxonomy context", "memory context")

        assert "CANDIDATE TAGS" not in prompt
        assert product["raw_design_copy"] in prompt
        assert "taxonomy context" in prompt


class TestPostprocessValidationAndFiltering:
    def test_confidence_threshold_filters_below_0_4(self):
        skill = MultiModalTaggerSkill()
        llm_output = [
            {"label": "minimalist", "category": "aesthetic_movement", "confidence": 0.39, "source_phrase": "x"},
            {"label": "performance", "category": "aesthetic_movement", "confidence": 0.4, "source_phrase": "y"},
        ]
        result = skill.postprocess({}, llm_output)

        labels = {t["label"] for t in result}
        assert "minimalist" not in labels  # 0.39 < 0.4, filtered
        assert "performance" in labels  # 0.4 is the inclusive boundary

    def test_unapproved_labels_are_rejected_even_at_high_confidence(self):
        skill = MultiModalTaggerSkill()
        llm_output = [
            {"label": "technical", "category": "aesthetic_movement", "confidence": 0.95, "source_phrase": "x"},
            {"label": "minimalist", "category": "aesthetic_movement", "confidence": 0.9, "source_phrase": "y"},
        ]
        result = skill.postprocess({}, llm_output)

        labels = {t["label"] for t in result}
        assert "technical" not in labels  # not in brand_taxonomy.json's approved vocabulary
        assert "minimalist" in labels

    def test_sorted_by_confidence_descending(self):
        skill = MultiModalTaggerSkill()
        llm_output = [
            {"label": "relaxed", "category": "fit_style", "confidence": 0.5, "source_phrase": "a"},
            {"label": "minimalist", "category": "aesthetic_movement", "confidence": 0.9, "source_phrase": "b"},
            {"label": "streamlined", "category": "aesthetic_movement", "confidence": 0.7, "source_phrase": "c"},
        ]
        result = skill.postprocess({}, llm_output)
        assert [t["confidence"] for t in result] == [0.9, 0.7, 0.5]

    def test_no_llm_output_returns_empty_list(self):
        skill = MultiModalTaggerSkill()
        assert skill.postprocess({}, None) == []


class TestMockedLLMEndToEnd:
    def test_test001_mocked_llm_produces_4_to_5_valid_tags(self, get_product, monkeypatch):
        product = get_product("TEST-001")

        def _mock_response(prompt):
            return [
                {"label": "minimalist", "category": "aesthetic_movement", "confidence": 0.85, "source_phrase": "technical minimalism"},
                {"label": "performance", "category": "aesthetic_movement", "confidence": 0.8, "source_phrase": "gear that performs"},
                {"label": "streamlined", "category": "aesthetic_movement", "confidence": 0.7, "source_phrase": "clean lines"},
                {"label": "relaxed fit", "category": "fit_style", "confidence": 0.6, "source_phrase": "Relaxed but not sloppy"},
                # Realistic but off-vocabulary — must be dropped by postprocess's
                # approved-vocabulary check, not silently allowed through.
                {"label": "technical", "category": "aesthetic_movement", "confidence": 0.75, "source_phrase": "technical minimalism"},
            ]

        monkeypatch.setattr(nodes_module, "call_llm", _mock_response)

        state = {"raw_design_copy": product["raw_design_copy"], "raw_product_description": product["raw_product_description"]}
        tags = multimodal_tagger_node(state)["multimodal_tags"]

        assert 4 <= len(tags) <= 5
        labels = {t["label"] for t in tags}
        assert "minimalist" in labels
        assert "performance" in labels
        assert "streamlined" in labels
        assert "technical" not in labels

    def test_test008_rich_copy_mocked_llm_8_plus_tags_multiple_categories(self, get_product, monkeypatch):
        """V-013: rich design copy -> 8+ tags across multiple categories."""
        product = get_product("TEST-008")

        def _mock_response(prompt):
            return [
                {"label": "structured", "category": "aesthetic_movement", "confidence": 0.9, "source_phrase": "cinched waist"},
                {"label": "flowy", "category": "aesthetic_movement", "confidence": 0.85, "source_phrase": "fluid elegance"},
                {"label": "heritage-inspired", "category": "aesthetic_movement", "confidence": 0.8, "source_phrase": "Renaissance portraiture"},
                {"label": "modern classic", "category": "aesthetic_movement", "confidence": 0.75, "source_phrase": "contemporary Scandi minimalism"},
                {"label": "Terracotta", "category": "color_palette", "confidence": 0.95, "source_phrase": "terracotta clay"},
                {"label": "Olive", "category": "color_palette", "confidence": 0.9, "source_phrase": "Mediterranean olive"},
                {"label": "Midnight Navy", "category": "color_palette", "confidence": 0.7, "source_phrase": "deep sea navy"},
                {"label": "date night", "category": "occasion", "confidence": 0.65, "source_phrase": "courtyard dinner"},
                {"label": "relaxed", "category": "fit_style", "confidence": 0.6, "source_phrase": "drapes with fluid elegance"},
            ]

        monkeypatch.setattr(nodes_module, "call_llm", _mock_response)

        state = {"raw_design_copy": product["raw_design_copy"], "raw_product_description": product["raw_product_description"]}
        tags = multimodal_tagger_node(state)["multimodal_tags"]

        assert len(tags) >= 8
        categories = {t["category"] for t in tags}
        assert len(categories) > 1
        # Descending confidence order preserved end-to-end through the node.
        confidences = [t["confidence"] for t in tags]
        assert confidences == sorted(confidences, reverse=True)


class TestNoLLMAvailableDegradesGracefully:
    def test_test001_node_without_real_llm_returns_empty_list_not_crash(self, get_product):
        """No mocking — this environment's call_llm genuinely has no API key.
        Code-only candidates exist but have no confidence scores, so
        postprocess correctly returns [] rather than fabricating one."""
        product = get_product("TEST-001")
        state = {"raw_design_copy": product["raw_design_copy"], "raw_product_description": product["raw_product_description"]}

        tags = multimodal_tagger_node(state)["multimodal_tags"]
        assert tags == []
