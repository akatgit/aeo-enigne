"""
SEO Migrator tests — skills/seo_migrator_skill.py + graph/nodes.py::seo_migrator_node.

The skill is LLM-first now (see the skill module's docstring): preprocess()
only decides whether there's raw_seo_meta worth sending to the LLM at all —
it does zero parsing. Field extraction is entirely the LLM's job;
postprocess() is where code re-enters, validating every taxonomy-governed
field (category/material/color) against data/brand_taxonomy.json before it's
allowed into migrated_fields. Node-level tests monkeypatch call_llm with a
canned response so they stay fast/deterministic/offline, same as the rest of
this project's node tests — see graph/llm.py's docstring for why call_llm()
degrading to None (missing/invalid key, network failure) is always a safe
path for postprocess() to handle, never a crash.
"""
import json
from pathlib import Path

from skills import SEOMigratorSkill
from graph import nodes as nodes_module
from graph.nodes import seo_migrator_node

EDGE_CASES = json.loads(
    (Path(__file__).resolve().parent.parent / "data" / "test_data_exhaustive.json").read_text(encoding="utf-8")
)["edge_case_inputs"]

_TEST001_LLM_OUTPUT = {
    "name": "TrailCo Ridgeline Waterproof Jacket - Forest Green",
    "description": "Lightweight waterproof hiking jacket with sealed seams and adjustable hood.",
    "category": "outerwear/jackets",
    "material": "recycled polyester",
    "color": "Forest Green",
    "confidence": 0.9,
}


def test_preprocess_flags_llm_needed_when_meta_present(get_product):
    """Non-empty raw_seo_meta always needs the LLM now — there's no
    regex-derived confidence that could let code skip the call."""
    product = get_product("TEST-001")
    skill = SEOMigratorSkill()

    preprocessed = skill.preprocess(product["raw_seo_meta"], product["raw_product_description"])

    assert preprocessed["needs_llm"] is True
    assert preprocessed["raw_html"] == product["raw_seo_meta"]
    assert preprocessed["raw_description"] == product["raw_product_description"]


def test_preprocess_empty_meta_skips_llm_no_crash(get_product):
    """TEST-005: raw_seo_meta is "". Must return cleanly — no crash, no LLM
    call for content that isn't there."""
    product = get_product("TEST-005")
    skill = SEOMigratorSkill()

    preprocessed = skill.preprocess(product["raw_seo_meta"], product["raw_product_description"])

    assert preprocessed["needs_llm"] is False
    assert preprocessed["raw_html"] == ""

    result = skill.postprocess(preprocessed, None)
    assert result["title"] == ""
    assert result["category"] == ""
    assert result["source_confidence"] == 0.0


def test_build_llm_context_returns_none_when_not_needed():
    skill = SEOMigratorSkill()
    preprocessed = skill.preprocess("")

    assert skill.build_llm_context(preprocessed, "taxonomy context") is None


def test_build_llm_context_includes_raw_html_and_taxonomy(get_product):
    product = get_product("TEST-001")
    skill = SEOMigratorSkill()
    preprocessed = skill.preprocess(product["raw_seo_meta"], product["raw_product_description"])

    prompt = skill.build_llm_context(preprocessed, "APPROVED_TERM_XYZ")

    assert product["raw_seo_meta"] in prompt
    assert "APPROVED_TERM_XYZ" in prompt
    assert "malformed" in prompt.lower()


def test_postprocess_merges_and_cleans_llm_output():
    """The full happy path: valid taxonomy terms pass through, name gets
    _clean_title()'d, confidence reflects all 5 core fields filled."""
    skill = SEOMigratorSkill()
    preprocessed = skill.preprocess("<title>anything</title>")

    result = skill.postprocess(preprocessed, _TEST001_LLM_OUTPUT)

    assert result["title"] == "TrailCo Ridgeline Waterproof Jacket - Forest Green"
    assert result["category"] == "outerwear/jackets"
    assert result["category_source"] == "llm"
    assert result["material"] == "recycled polyester"
    assert result["color"] == "Forest Green"
    assert result["source_confidence"] == 1.0


def test_postprocess_drops_fields_not_in_taxonomy():
    """An LLM hallucination/invalid term must never reach migrated_fields —
    postprocess() is the enforcement point, not just a passthrough merge."""
    skill = SEOMigratorSkill()
    preprocessed = skill.preprocess("<title>anything</title>")

    result = skill.postprocess(preprocessed, {
        "name": "Some Product",
        "description": "A description.",
        "category": "outerwear/jackets",  # valid
        "material": "unobtainium",         # not an approved term
        "color": "Mauve",                  # not an approved color
        "confidence": 0.9,
    })

    assert result["category"] == "outerwear/jackets"
    assert result["material"] is None
    assert result["material_source"] == "unresolved"
    assert result["color"] is None
    assert result["color_source"] == "unresolved"
    # 3 of 5 core fields (name, description, category) survived validation.
    assert result["source_confidence"] == 0.6


def test_postprocess_handles_missing_llm_output_without_crashing():
    """needs_llm=True but the LLM call failed/returned None (no key,
    network error, bad JSON) — postprocess() must still return complete,
    valid, empty-but-safe output rather than raising."""
    skill = SEOMigratorSkill()
    preprocessed = skill.preprocess("<title>Some Product</title>")

    result = skill.postprocess(preprocessed, None)

    assert result["title"] == ""
    assert result["category"] == ""
    assert result["material"] is None
    assert result["color"] is None
    assert result["source_confidence"] == 0.0


def test_malformed_html_flows_through_without_crashing():
    """Broken/unclosed tags, missing quotes — preprocess() does no parsing
    at all now, so there's nothing for malformed markup to break; it just
    gets handed to the LLM as raw text. The LLM's best-effort extraction is
    then validated the same as any other response."""
    raw_seo_meta = EDGE_CASES["meta_tags_malformed_html"]["raw_seo_meta"]
    skill = SEOMigratorSkill()

    preprocessed = skill.preprocess(raw_seo_meta, "")
    assert preprocessed["needs_llm"] is True

    prompt = skill.build_llm_context(preprocessed, "taxonomy")
    assert raw_seo_meta in prompt

    # Simulate a plausible best-effort LLM response to this malformed input —
    # it found a name and description but genuinely couldn't tell material/
    # color/category from what's left of the markup.
    result = skill.postprocess(preprocessed, {
        "name": "Broken Tag",
        "description": "",
        "confidence": 0.3,
    })

    assert isinstance(result, dict)
    assert result["title"] == "Broken Tag"
    assert result["category"] == ""
    assert result["material"] is None
    assert result["source_confidence"] == 0.2  # only "name" of the 5 core fields


def test_urgency_language_title_strips_promotional_words():
    """_clean_title must strip 'LAST CHANCE' (and the rest of its denylist)
    without mangling the surrounding words, and must run on whatever name
    the LLM returns."""
    skill = SEOMigratorSkill()
    preprocessed = skill.preprocess(
        EDGE_CASES["product_with_urgency_language"]["raw_seo_meta"],
    )

    result = skill.postprocess(preprocessed, {
        "name": "LAST CHANCE: TrailCo Limited Edition Jacket - Almost Gone!",
        "description": "",
    })

    title = result["title"]
    assert "LAST CHANCE" not in title.upper()
    # Regression check: stripping a mid-title promotional word must not fuse
    # its neighbors together (this was a real bug: "TrailCo Limited Edition"
    # collapsed into "TrailCoEdition" because the old regex consumed both
    # surrounding spaces).
    assert "TrailCoEdition" not in title
    assert "TrailCo Edition" in title


def _stub_call_llm(prompt):
    if prompt and "RAW HTML:" in prompt:
        return _TEST001_LLM_OUTPUT
    return None


def test_node_calls_llm_and_produces_valid_output_for_clean_html(get_product, monkeypatch):
    """Node-level check for TEST-001 (clean HTML): needs_llm=True must mean
    call_llm actually gets invoked (unlike the old regex-first skill, there's
    no code path that can skip it), and the result must be valid,
    taxonomy-validated output."""
    product = get_product("TEST-001")
    monkeypatch.setattr(nodes_module, "call_llm", _stub_call_llm)

    state = {"raw_seo_meta": product["raw_seo_meta"], "raw_product_description": product["raw_product_description"]}
    result = seo_migrator_node(state)["migrated_fields"]

    assert result["category"] == "outerwear/jackets"
    assert result["material"] == "recycled polyester"
    assert result["color"] == "Forest Green"
    assert result["source_confidence"] == 1.0


def test_node_produces_valid_output_for_malformed_html(monkeypatch):
    """Node-level check for the malformed-HTML edge case: the node must not
    crash and must still hand back complete, valid (if lower-confidence)
    structured output."""
    raw_seo_meta = EDGE_CASES["meta_tags_malformed_html"]["raw_seo_meta"]

    def _stub(prompt):
        assert raw_seo_meta in prompt
        return {"name": "Broken Tag", "description": "", "confidence": 0.3}

    monkeypatch.setattr(nodes_module, "call_llm", _stub)

    state = {"raw_seo_meta": raw_seo_meta, "raw_product_description": ""}
    result = seo_migrator_node(state)["migrated_fields"]

    assert isinstance(result, dict)
    assert result["title"] == "Broken Tag"
    assert result["category"] == ""
    assert 0.0 < result["source_confidence"] < 1.0


def test_test005_node_handles_empty_meta_without_crashing(get_product, monkeypatch):
    product = get_product("TEST-005")

    def _explode(prompt):
        raise AssertionError("call_llm should not be invoked when needs_llm is False")

    monkeypatch.setattr(nodes_module, "call_llm", _explode)

    state = {"raw_seo_meta": product["raw_seo_meta"], "raw_product_description": product["raw_product_description"]}
    result = seo_migrator_node(state)["migrated_fields"]

    assert result["source_confidence"] == 0.0
