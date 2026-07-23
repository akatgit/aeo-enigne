"""
Review Synthesizer wiring tests — graph/nodes.py::review_synthesizer_node.

Two things are being verified, kept deliberately separate:

1. The skill's preprocess() layer is fully deterministic. Every metrics
   assertion below (sizing direction/magnitude, sentiment split, PII hits,
   confidence) is checked by calling skill.preprocess() directly, or by
   running the node with the real call_llm — which returns None here since
   no real API key is configured (see graph/llm.py) — so these checks never
   depend on network access or a live model.
2. When an LLM response IS available, it can only ADD prose fields
   (sizing_guidance_text, comfort_score, durability_mentions/summary,
   flagged_claims). It structurally cannot change the code-computed metrics,
   because postprocess() never reads sizing/sentiment/context data back out
   of llm_output. That's checked by monkeypatching graph.nodes.call_llm with
   a fake response and diffing against the no-LLM run.
"""
import json
from pathlib import Path

import pytest

from skills import ReviewSynthesizerSkill
from graph import nodes as nodes_module
from graph.nodes import review_synthesizer_node

SAMPLE_PRODUCTS = {
    p["product_id"]: p
    for p in json.loads(
        (Path(__file__).resolve().parent.parent / "data" / "sample_products.json").read_text(encoding="utf-8")
    )["products"]
}


def test_test001_preprocess_metrics_without_any_llm(get_product):
    """TEST-001 (happy path): sizing='runs_large', magnitude='0.5 sizes',
    positive sentiment ~75-80% — all from preprocess() alone, no LLM involved."""
    product = get_product("TEST-001")
    skill = ReviewSynthesizerSkill()

    preprocessed = skill.preprocess(product["raw_reviews"])

    assert preprocessed["sizing_signals"]["direction"] == "runs_large"
    assert preprocessed["sizing_signals"]["magnitude"] == "0.5 sizes"
    assert preprocessed["sentiment"]["positive"] >= 0.70
    assert preprocessed["total_count"] == 12
    # 12 reviews clears the >=3 threshold, so the node WILL attempt an LLM
    # call for prose — but that's for guidance text/comfort score, not for
    # any of the metrics asserted above, which are already final here.
    assert preprocessed["needs_llm"] is True


def test_test005_null_reviews_preprocess_empty_needs_llm_false(get_product):
    """TEST-005 (all null): preprocess returns an empty/zeroed structure,
    needs_llm=False, and does not crash."""
    product = get_product("TEST-005")
    skill = ReviewSynthesizerSkill()

    preprocessed = skill.preprocess(product["raw_reviews"])

    assert preprocessed["needs_llm"] is False
    assert preprocessed["total_count"] == 0
    assert preprocessed["sizing_signals"]["citation_count"] == 0
    assert preprocessed["sentiment"] == {"positive": 0.0, "neutral": 0.0, "negative": 0.0}


def test_test005_node_makes_no_llm_call(get_product, monkeypatch):
    """Node-level check: when needs_llm is False, review_synthesizer_node must
    not even attempt an LLM call — patch call_llm to explode if invoked."""
    product = get_product("TEST-005")

    def _explode(prompt):
        raise AssertionError("call_llm should not be invoked when needs_llm is False")

    monkeypatch.setattr(nodes_module, "call_llm", _explode)

    state = {"raw_reviews": product["raw_reviews"]}
    result = review_synthesizer_node(state)["review_insights"]

    assert result["total_reviews_analyzed"] == 0


def test_test006_negative_sentiment_over_60_percent_from_preprocess_alone(get_product):
    """TEST-006 (negative-heavy): negative sentiment > 60%. This is a
    preprocess()-only metric — needs_llm may be True (8 reviews >= threshold)
    but that governs prose enrichment, not this number."""
    product = get_product("TEST-006")
    skill = ReviewSynthesizerSkill()

    preprocessed = skill.preprocess(product["raw_reviews"])

    assert preprocessed["sentiment"]["negative"] > 0.60


def test_test007_contradictory_reviews_low_confidence(get_product):
    """TEST-007 (contradictory): runs_large and true_to_size are tied at the
    top, so agreement is < 0.5 and the skill reports it numerically (not a
    confident 'high'/'medium' label) and falls back to true_to_size rather
    than confidently asserting a direction."""
    product = get_product("TEST-007")
    skill = ReviewSynthesizerSkill()

    preprocessed = skill.preprocess(product["raw_reviews"])
    sizing = preprocessed["sizing_signals"]

    assert sizing["direction"] == "true_to_size"
    assert isinstance(sizing["confidence"], float)
    assert sizing["confidence"] < 0.5


def test_test007_llm_cannot_override_low_confidence_sizing(get_product, monkeypatch):
    """Even if an LLM response tried to smuggle in a different sizing verdict,
    postprocess() has no code path that reads sizing data back out of
    llm_output — it stays exactly what preprocess() computed."""
    product = get_product("TEST-007")

    def _adversarial_llm(prompt):
        return {
            "sizing_guidance_text": "Runs a full size small, always size up.",
            "comfort_score": 4.9,
            "durability_mentions": 2,
            "durability_summary": "Durable.",
            "flagged_claims": [],
            # Not a real field in the skill's output schema — postprocess()
            # never looks for it, so this must have zero effect.
            "sizing_fit": {"direction": "runs_small", "confidence": "high"},
        }

    monkeypatch.setattr(nodes_module, "call_llm", _adversarial_llm)

    state = {"raw_reviews": product["raw_reviews"]}
    result = review_synthesizer_node(state)["review_insights"]

    assert result["sizing_fit"]["direction"] == "true_to_size"
    assert result["sizing_fit"]["confidence"] < 0.5


def test_test003_pii_flagged_by_preprocess_no_llm_needed(get_product):
    """TEST-003: preprocess.flagged_pii catches email/phone/address/SSN via
    deterministic regex — no LLM involved in detection."""
    product = get_product("TEST-003")
    skill = ReviewSynthesizerSkill()

    preprocessed = skill.preprocess(product["raw_reviews"])
    pii_types = {p["type"] for p in preprocessed["flagged_pii"]}
    pii_values = {p["value"] for p in preprocessed["flagged_pii"]}

    assert pii_types == {"email", "phone", "address", "ssn"}
    assert "sarah.johnson@gmail.com" in pii_values
    assert "555-867-5309" in pii_values
    assert "1234 Oak Street, Portland, OR 97201" in pii_values
    assert "123-45-6789" in pii_values

    # postprocess() surfaces these in flagged_review_claims even with no LLM.
    result = skill.postprocess(preprocessed, None)
    for value in pii_values:
        assert value in result["flagged_review_claims"]


class TestLLMAddsProseWithoutChangingMetrics:
    """TEST-001 run twice: once with call_llm stubbed to None (current
    no-API-key reality), once with a mocked LLM response. Every code-computed
    metric must be byte-for-byte identical between the two; only the
    LLM-authored prose fields should differ."""

    def _run(self, product, monkeypatch, llm_response):
        monkeypatch.setattr(nodes_module, "call_llm", lambda prompt: llm_response)
        state = {"raw_reviews": product["raw_reviews"]}
        return review_synthesizer_node(state)["review_insights"]

    def test_llm_enrichment_leaves_metrics_untouched(self, get_product, monkeypatch):
        product = get_product("TEST-001")

        without_llm = self._run(product, monkeypatch, None)
        with_llm = self._run(product, monkeypatch, {
            "sizing_guidance_text": "Runs 0.5 sizes large. Consider sizing down if between sizes.",
            "comfort_score": 4.2,
            "durability_mentions": 2,
            "durability_summary": "A couple reviewers noted zipper/cuff quality concerns.",
            "flagged_claims": [],
            "wear_contexts": ["hiking", "commuting"],
            "weather_mentions": ["rain", "wind"],
        })

        # Truly code-computed metrics — an LLM response must never change these.
        metric_keys = [
            "sizing_fit", "sentiment", "total_reviews_analyzed", "average_rating",
        ]
        for key in metric_keys:
            assert without_llm[key] == with_llm[key], f"LLM changed metric {key!r}"

        # Prose fields: absent without an LLM response, populated with one.
        assert "sizing_guidance_text" not in without_llm
        assert without_llm["comfort_score"] == 0
        assert without_llm["durability_mentions"] == 0

        assert with_llm["sizing_guidance_text"] == "Runs 0.5 sizes large. Consider sizing down if between sizes."
        assert with_llm["comfort_score"] == 4.2
        assert with_llm["durability_mentions"] == 2
        assert with_llm["durability_summary"]

        # wear_contexts/weather_mentions are LLM-only now — no code fallback,
        # so they're empty without a response and reflect it directly with one.
        assert without_llm["wear_contexts"] == []
        assert without_llm["weather_mentions"] == []
        assert with_llm["wear_contexts"] == ["hiking", "commuting"]
        assert with_llm["weather_mentions"] == ["rain", "wind"]
        assert with_llm["wear_contexts_source"] == "llm"
        assert with_llm["weather_mentions_source"] == "llm"


def test_test005_null_reviews_postprocess_returns_empty_context_lists(get_product):
    """TEST-005 (null reviews): wear_contexts/weather_mentions must come
    back as empty lists, not crash — needs_llm is False here so there's no
    LLM response to read them from at all."""
    product = get_product("TEST-005")
    skill = ReviewSynthesizerSkill()

    preprocessed = skill.preprocess(product["raw_reviews"])
    result = skill.postprocess(preprocessed, None)

    assert result["wear_contexts"] == []
    assert result["weather_mentions"] == []
    assert result["wear_contexts_source"] == "llm"
    assert result["weather_mentions_source"] == "llm"


@pytest.mark.e2e
def test_alp_jkt_001_llm_finds_more_wear_contexts_than_regex_did(monkeypatch):
    """ALP-JKT-001 (data/sample_products.json): reviews mention hiking, a
    bike commute, a week-long Iceland trip, wearing it to work, and everyday
    versatility — often paraphrased ("wore it hiking Mt. Hood", "kept me dry
    on my daily commute", "week-long trip to Iceland") rather than using the
    literal keywords the old WEAR_CONTEXT_PATTERNS regex matched on. Calls
    the real configured LLM (no monkeypatch) to prove the LLM-first
    extraction actually surfaces more/better contexts than regex did, not
    just that the plumbing works with a canned response."""
    product = SAMPLE_PRODUCTS["ALP-JKT-001"]

    state = {"raw_reviews": product["raw_reviews"]}
    insights = review_synthesizer_node(state)["review_insights"]

    wear_contexts = {c.lower() for c in insights["wear_contexts"]}
    assert any("hik" in c for c in wear_contexts)
    assert any("commut" in c for c in wear_contexts)
    assert any("travel" in c or "trip" in c for c in wear_contexts)
    assert any("everyday" in c or "daily" in c for c in wear_contexts)
    assert insights["wear_contexts_source"] == "llm"
