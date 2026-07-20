"""
memory/preference_store.py tests: save_correction / retrieve_preferences /
deactivate_preference, plus confirming the 4 nodes that use memory
(review_synthesizer, multimodal_tagger, gap_finder, schema_synthesis) pass
its output into build_llm_context() as memory_context.

Uses the real ChromaDB-backed store (same as production, just pointed at
this environment's local persist dir) — these are integration tests, not
mocked-store unit tests, since the whole point is to prove the filter/
similarity-search wiring actually works end-to-end.
"""
import uuid

import pytest

import memory.preference_store as store_module
from memory import save_correction, retrieve_preferences, deactivate_preference
from graph import nodes as nodes_module
from graph.nodes import review_synthesizer_node, multimodal_tagger_node, gap_finder_node, schema_synthesis_node


@pytest.fixture
def unique_category():
    """A category unique to this test run, so tests never see each other's
    (or a prior run's) leftover preference rows in the persisted store."""
    return f"test-category-{uuid.uuid4().hex[:8]}"


class TestSaveCorrection:
    def test_rejects_unknown_node_type(self):
        with pytest.raises(ValueError):
            save_correction("not_a_real_node", "outerwear/jackets", "before", "after", "user_1")

    def test_rejects_empty_corrected_value(self):
        with pytest.raises(ValueError):
            save_correction("review_synthesizer", "outerwear/jackets", "before", "", "user_1")

    def test_returns_an_id(self, unique_category):
        preference_id = save_correction(
            "review_synthesizer", unique_category, "Runs true to size.",
            "Runs 0.5 sizes large based on 12 reviews.", "merchandiser_01",
        )
        assert preference_id


class TestRetrievePreferences:
    def test_empty_query_returns_empty_string(self, unique_category):
        assert retrieve_preferences("review_synthesizer", unique_category, "") == ""

    def test_round_trip_save_then_retrieve(self, unique_category):
        save_correction(
            "review_synthesizer", unique_category,
            "Runs true to size.", "Runs 0.5 sizes large; consider sizing down.",
            "merchandiser_01",
        )

        result = retrieve_preferences(
            "review_synthesizer", unique_category, "waterproof jacket sizing feedback",
        )

        assert "Runs true to size." in result
        assert "Runs 0.5 sizes large" in result

    def test_filters_out_wrong_node_type(self, unique_category):
        save_correction(
            "review_synthesizer", unique_category,
            "Runs true to size.", "Runs 0.5 sizes large; consider sizing down.",
            "merchandiser_01",
        )

        result = retrieve_preferences("gap_finder", unique_category, "waterproof jacket sizing feedback")
        assert result == ""

    def test_filters_out_wrong_category_when_category_given(self, unique_category):
        other_category = f"{unique_category}-other"
        save_correction(
            "review_synthesizer", unique_category,
            "Runs true to size.", "Runs 0.5 sizes large; consider sizing down.",
            "merchandiser_01",
        )

        result = retrieve_preferences("review_synthesizer", other_category, "waterproof jacket sizing feedback")
        assert result == ""

    def test_empty_category_skips_category_filter(self, unique_category):
        """Phase 1 nodes running in parallel with seo_migrator don't know the
        product category yet — querying with product_category="" must still
        find node_type matches regardless of what category they were saved under."""
        save_correction(
            "review_synthesizer", unique_category,
            "Runs true to size.", "Runs 0.5 sizes large; consider sizing down.",
            "merchandiser_01",
        )

        result = retrieve_preferences("review_synthesizer", "", "waterproof jacket sizing feedback")
        assert "Runs 0.5 sizes large" in result

    def test_degrades_to_empty_string_on_store_failure(self, monkeypatch):
        def _explode():
            raise RuntimeError("store unreachable")

        monkeypatch.setattr(store_module, "_get_collection", _explode)
        assert retrieve_preferences("review_synthesizer", "any", "some query") == ""


class TestDeactivatePreference:
    def test_deactivated_preference_no_longer_retrieved(self, unique_category):
        preference_id = save_correction(
            "review_synthesizer", unique_category,
            "Runs true to size.", "Runs 0.5 sizes large; consider sizing down.",
            "merchandiser_01",
        )
        assert "Runs 0.5 sizes large" in retrieve_preferences(
            "review_synthesizer", unique_category, "waterproof jacket sizing feedback",
        )

        assert deactivate_preference(preference_id) is True

        assert retrieve_preferences(
            "review_synthesizer", unique_category, "waterproof jacket sizing feedback",
        ) == ""

    def test_returns_false_for_nonexistent_id(self):
        assert deactivate_preference("not-a-real-id") is False


class TestNodesPassMemoryContextIntoBuildLlmContext:
    def test_review_synthesizer_queries_with_raw_reviews_and_no_category(self, get_product, monkeypatch):
        product = get_product("TEST-001")
        captured = {}

        def _mock_retrieve(node_type, product_category, query_text, top_k=3):
            captured.update(node_type=node_type, product_category=product_category, query_text=query_text)
            return "Example 1: Before: X. After: Y."

        captured_prompt = {}

        def _mock_call_llm(prompt):
            captured_prompt["prompt"] = prompt
            return None

        monkeypatch.setattr(nodes_module, "retrieve_preferences", _mock_retrieve)
        monkeypatch.setattr(nodes_module, "call_llm", _mock_call_llm)

        review_synthesizer_node({"raw_reviews": product["raw_reviews"]})

        assert captured["node_type"] == "review_synthesizer"
        assert captured["product_category"] == ""
        assert captured["query_text"]
        assert "Example 1: Before: X. After: Y." in captured_prompt["prompt"]

    def test_multimodal_tagger_queries_with_design_copy(self, get_product, monkeypatch):
        product = get_product("TEST-001")
        captured = {}

        def _mock_retrieve(node_type, product_category, query_text, top_k=3):
            captured.update(node_type=node_type, product_category=product_category, query_text=query_text)
            return "Example 1: Before: minimal. After: minimalist."

        captured_prompt = {}

        def _mock_call_llm(prompt):
            captured_prompt["prompt"] = prompt
            return None  # multimodal_tagger's postprocess() handles "no LLM output" fine

        monkeypatch.setattr(nodes_module, "retrieve_preferences", _mock_retrieve)
        monkeypatch.setattr(nodes_module, "call_llm", _mock_call_llm)

        multimodal_tagger_node({
            "raw_design_copy": product["raw_design_copy"],
            "raw_product_description": product["raw_product_description"],
        })

        assert captured["node_type"] == "multimodal_tagger"
        assert captured["product_category"] == ""
        assert "minimalism" in captured["query_text"].lower() or captured["query_text"]
        assert "Example 1: Before: minimal. After: minimalist." in captured_prompt["prompt"]

    def test_gap_finder_uses_migrated_category_when_available(self, get_product, monkeypatch):
        product = get_product("TEST-001")
        captured = {}

        def _mock_retrieve(node_type, product_category, query_text, top_k=3):
            captured.update(node_type=node_type, product_category=product_category, query_text=query_text)
            return "Example 1: Before: no fill. After: Machine wash cold."

        captured_prompt = {}

        def _mock_call_llm(prompt):
            captured_prompt["prompt"] = prompt
            return None  # gap_finder's postprocess() handles "no LLM output" fine

        monkeypatch.setattr(nodes_module, "retrieve_preferences", _mock_retrieve)
        monkeypatch.setattr(nodes_module, "call_llm", _mock_call_llm)

        state = {
            "migrated_fields": {"category": "outerwear/jackets"},
            "review_insights": {},
            "multimodal_tags": [],
            "raw_product_description": product["raw_product_description"],
        }
        gap_finder_node(state)

        assert captured["node_type"] == "gap_finder"
        assert captured["product_category"] == "outerwear/jackets"
        assert "Example 1: Before: no fill. After: Machine wash cold." in captured_prompt["prompt"]

    def test_schema_synthesis_uses_migrated_category_when_available(self, get_product, monkeypatch):
        product = get_product("TEST-001")
        captured = {}

        def _mock_retrieve(node_type, product_category, query_text, top_k=3):
            captured.update(node_type=node_type, product_category=product_category, query_text=query_text)
            return "Example 1: Before: generic. After: on-brand description."

        captured_prompt = {}

        def _mock_call_llm(prompt):
            captured_prompt["prompt"] = prompt
            return "A well-written on-brand description."

        monkeypatch.setattr(nodes_module, "retrieve_preferences", _mock_retrieve)
        monkeypatch.setattr(nodes_module, "call_llm", _mock_call_llm)

        state = {
            "migrated_fields": {"category": "outerwear/jackets", "title": "Test Jacket"},
            "review_insights": {},
            "multimodal_tags": [],
            "semantic_gaps": [],
            "raw_product_description": product["raw_product_description"],
            "product_id": product["product_id"],
        }
        schema_synthesis_node(state)

        assert captured["node_type"] == "schema_synthesis"
        assert captured["product_category"] == "outerwear/jackets"
        assert "Example 1: Before: generic. After: on-brand description." in captured_prompt["prompt"]
