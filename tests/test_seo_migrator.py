"""
SEO Migrator wiring tests — graph/nodes.py::seo_migrator_node.

Mirrors tests/test_review_synthesizer.py's approach: metrics/fields asserted
here come from skill.preprocess() (and postprocess() with llm_output=None),
which is fully deterministic. The node itself is only exercised where the
point is specifically to confirm the LLM gating (needs_llm=False -> no call
attempted at all) rather than a field value.
"""
import json
from pathlib import Path

from skills import SEOMigratorSkill
from graph import nodes as nodes_module
from graph.nodes import seo_migrator_node

EDGE_CASES = json.loads(
    (Path(__file__).resolve().parent.parent / "data" / "test_data_exhaustive.json").read_text(encoding="utf-8")
)["edge_case_inputs"]


def test_test001_preprocess_extracts_core_fields_no_llm(get_product):
    """TEST-001: title, description, category, material, color all extracted
    cleanly by code alone. needs_llm must be False."""
    product = get_product("TEST-001")
    skill = SEOMigratorSkill()

    preprocessed = skill.preprocess(product["raw_seo_meta"], product["raw_product_description"])
    extracted = preprocessed["extracted_fields"]

    assert preprocessed["needs_llm"] is False
    assert preprocessed["ambiguous_fields"] == []
    assert preprocessed["source_confidence"] == 1.0
    assert "Ridgeline" in extracted["name"]
    assert extracted["description"]
    assert extracted["category"] == "outerwear/jackets"
    assert extracted["material"] is not None
    assert extracted["color"] is not None


def test_test001_node_makes_no_llm_call(get_product, monkeypatch):
    """Node-level check: needs_llm=False must mean call_llm is never even
    attempted, not just that its result gets discarded."""
    product = get_product("TEST-001")

    def _explode(prompt):
        raise AssertionError("call_llm should not be invoked when needs_llm is False")

    monkeypatch.setattr(nodes_module, "call_llm", _explode)

    state = {"raw_seo_meta": product["raw_seo_meta"], "raw_product_description": product["raw_product_description"]}
    result = seo_migrator_node(state)["migrated_fields"]

    assert result["category"] == "outerwear/jackets"
    assert result["source_confidence"] == 1.0


def test_test004_sparse_meta_needs_llm_for_unresolved_field(get_product):
    """TEST-004 (sparse): title/description/category/color all resolve from
    the little text available, but material can't be found anywhere in it —
    that's genuinely ambiguous, so needs_llm must be True."""
    product = get_product("TEST-004")
    skill = SEOMigratorSkill()

    preprocessed = skill.preprocess(product["raw_seo_meta"], product["raw_product_description"])

    assert preprocessed["needs_llm"] is True
    assert "material" in preprocessed["ambiguous_fields"]
    assert preprocessed["extracted_fields"].get("category") == "accessories/bags"
    # Only one of five core fields is unresolved -> confidence is not "zero",
    # just short of perfect.
    assert 0.5 < preprocessed["source_confidence"] < 1.0


def test_test005_empty_meta_zero_confidence_no_llm_no_crash(get_product):
    """TEST-005: raw_seo_meta is "". Must return cleanly — no crash, no
    fields, confidence 0, and no LLM needed for content that isn't there."""
    product = get_product("TEST-005")
    skill = SEOMigratorSkill()

    preprocessed = skill.preprocess(product["raw_seo_meta"], product["raw_product_description"])

    assert preprocessed["source_confidence"] == 0.0
    assert preprocessed["needs_llm"] is False
    assert preprocessed["extracted_fields"] == {}

    result = skill.postprocess(preprocessed, None)
    assert result["title"] == ""
    assert result["category"] == ""


def test_test005_node_handles_empty_meta_without_crashing(get_product):
    product = get_product("TEST-005")
    state = {"raw_seo_meta": product["raw_seo_meta"], "raw_product_description": product["raw_product_description"]}

    result = seo_migrator_node(state)["migrated_fields"]

    assert result["source_confidence"] == 0.0


def test_malformed_html_handled_gracefully_no_crash():
    """Broken/unclosed tags, missing quotes — regex-based parsing must
    degrade to best-effort extraction rather than raising."""
    raw_seo_meta = EDGE_CASES["meta_tags_malformed_html"]["raw_seo_meta"]
    skill = SEOMigratorSkill()

    preprocessed = skill.preprocess(raw_seo_meta, "")

    assert preprocessed["source_confidence"] < 0.5
    assert isinstance(preprocessed["extracted_fields"], dict)
    result = skill.postprocess(preprocessed, None)
    assert isinstance(result, dict)


def test_urgency_language_title_strips_promotional_words():
    """_clean_title must strip 'LAST CHANCE' (and the rest of its denylist)
    without mangling the surrounding words."""
    raw_seo_meta = EDGE_CASES["product_with_urgency_language"]["raw_seo_meta"]
    skill = SEOMigratorSkill()

    preprocessed = skill.preprocess(raw_seo_meta, "")
    result = skill.postprocess(preprocessed, None)

    title = result["title"]
    assert "LAST CHANCE" not in title.upper()
    # Regression check: stripping a mid-title promotional word must not fuse
    # its neighbors together (this was a real bug: "TrailCo Limited Edition"
    # collapsed into "TrailCoEdition" because the old regex consumed both
    # surrounding spaces).
    assert "TrailCoEdition" not in title
    assert "TrailCo Edition" in title


class TestMostProductsDoNotNeedAnLLMCall:
    def test_majority_of_test_products_resolve_without_llm(self, test_data):
        """Sanity check on the overall claim: across the 10 exhaustive test
        products, most should have clean-enough meta tags that needs_llm is
        False for the SEO migrator."""
        skill = SEOMigratorSkill()
        results = []
        for product in test_data["test_products"]:
            preprocessed = skill.preprocess(product.get("raw_seo_meta", ""), product.get("raw_product_description", ""))
            results.append(preprocessed["needs_llm"])

        needs_llm_count = sum(results)
        assert needs_llm_count < len(results) / 2
