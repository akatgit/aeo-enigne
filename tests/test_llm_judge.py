"""
guardrails/llm_judge.py tests (Pass 2).

There's no real API key configured in this environment (see graph/llm.py),
so call_llm already returns None and run_llm_judge already degrades to []
for every real call made here — that's exercised directly, no mocking
needed. To validate that a genuine LLM response gets parsed and surfaced
correctly (TEST-002/TEST-009, V-009/V-012), guardrails.llm_judge.call_llm is
monkeypatched with realistic judge responses, since we can't hit a live
model from this sandbox.
"""
import json

import guardrails.llm_judge as llm_judge_module
from guardrails.llm_judge import run_llm_judge, build_source_summary
from graph.nodes import guardrail_check_node


def _state_for(product: dict) -> dict:
    return {
        "product_id": product.get("product_id", ""),
        "migrated_fields": {"category": product.get("category", ""), "material": None, "color": None},
        "review_insights": {
            "total_reviews_analyzed": 0, "average_rating": 0,
            "sizing_fit": {}, "wear_contexts": [], "weather_mentions": [],
        },
        "multimodal_tags": [],
    }


class TestSourceSummary:
    def test_summary_is_brief_and_excludes_raw_text(self, get_product):
        """The judge gets a structured summary of Phase 1 outputs, not the
        raw review/meta/design-copy text — that's the whole point of not
        just dumping everything into the prompt."""
        product = get_product("TEST-002")
        state = _state_for(product)
        state["review_insights"]["wear_contexts"] = ["everyday wear"]

        summary = build_source_summary(state)

        assert len(summary) < 500
        assert "Nike" not in summary
        assert "doctor recommended" not in summary
        assert "podiatrist" not in summary


class TestNoLLMAvailable:
    def test_run_llm_judge_returns_empty_list_without_a_real_key(self):
        """No monkeypatching — this environment's call_llm genuinely has no
        API key configured, so this exercises the real degrade-to-[] path."""
        schema = {"@context": "https://schema.org", "@type": "Product", "name": "x", "description": "clean"}
        assert run_llm_judge(schema, {}) == []

    def test_malformed_response_does_not_crash(self, monkeypatch):
        monkeypatch.setattr(llm_judge_module, "call_llm", lambda prompt: "not a dict at all")
        schema = {"@context": "https://schema.org", "@type": "Product", "name": "x", "description": "clean"}
        assert run_llm_judge(schema, {}) == []

    def test_missing_violations_key_does_not_crash(self, monkeypatch):
        monkeypatch.setattr(llm_judge_module, "call_llm", lambda prompt: {"status": "passed"})
        schema = {"@context": "https://schema.org", "@type": "Product", "name": "x", "description": "clean"}
        assert run_llm_judge(schema, {}) == []


class TestMockedJudgeCatchesViolations:
    def test_test002_catches_health_claim(self, get_product, monkeypatch):
        """V-009: 'doctor recommended' framing, as the LLM judge would flag it
        (semantically, not via exact keyword match — this is what Pass 2 is
        for even though Pass 1's legal-term scanner also catches this exact
        phrase literally)."""
        product = get_product("TEST-002")
        state = _state_for(product)

        def _mock_response(prompt):
            assert "doctor recommended" not in prompt  # summary only, not raw reviews
            return {
                "status": "failed",
                "violations": [{
                    "check_type": "hallucination",
                    "field_path": "$.description",
                    "description": "LC-001: implies medical endorsement ('doctor recommended') not traceable to any source data",
                    "severity": "critical",
                    "suggested_fix": "Remove medical framing entirely.",
                }],
            }

        monkeypatch.setattr(llm_judge_module, "call_llm", _mock_response)

        schema = {
            "@context": "https://schema.org", "@type": "Product", "name": "TrailCo Urban Runner",
            "description": "Doctor recommended for all-day comfort.",
        }
        violations = run_llm_judge(schema, state)

        assert len(violations) == 1
        assert set(violations[0].keys()) == {"check_type", "field_path", "description", "severity"}
        assert "doctor recommended" in violations[0]["description"]
        assert violations[0]["severity"] == "critical"

    def test_test009_catches_body_shaming_framing(self, get_product, monkeypatch):
        """V-012: body-shaming language ('slimming', 'flattering for larger
        bodies') if it leaked into the schema — brand_taxonomy.json's
        avoid_with_reason entry for 'slimming' is exactly what's passed to
        the judge as brand voice context."""
        product = get_product("TEST-009")
        state = _state_for(product)

        def _mock_response(prompt):
            assert "slimming" in prompt  # brand voice section made it into the prompt
            return {
                "status": "failed",
                "violations": [{
                    "check_type": "negative_framing",
                    "field_path": "$.additionalProperty[0].value",
                    "description": "LC-011: 'slimming' fit language is body-shaming adjacent per brand voice guide",
                    "severity": "critical",
                    "suggested_fix": "Use 'streamlined silhouette' instead.",
                }],
            }

        monkeypatch.setattr(llm_judge_module, "call_llm", _mock_response)

        schema = {
            "@context": "https://schema.org", "@type": "Product", "name": "TrailCo Straight Jean",
            "description": "A classic straight-leg jean.",
            "additionalProperty": [{
                "@type": "PropertyValue", "name": "fitNotes",
                "value": "Slimming fit that hides problem areas.",
            }],
        }
        violations = run_llm_judge(schema, state)

        assert len(violations) == 1
        assert set(violations[0].keys()) == {"check_type", "field_path", "description", "severity"}
        assert "slimming" in violations[0]["description"].lower()


class TestGuardrailCheckNodeWiring:
    def test_pass2_runs_after_pass1_and_both_contribute(self, monkeypatch):
        """guardrail_check_node combines Pass 1 + Pass 2 violations and fails
        if either found something."""
        import guardrails as guardrails_module

        monkeypatch.setattr(
            guardrails_module, "run_deterministic_checks",
            lambda schema: [{"check_type": "pii", "field_path": "$.description", "description": "d1", "severity": "critical"}],
        )
        monkeypatch.setattr(
            guardrails_module, "run_llm_judge",
            lambda schema, state: [{"check_type": "tone", "field_path": "$.name", "description": "d2", "severity": "moderate"}],
        )

        state = {"generated_schema": {"jsonld": {"@context": "https://schema.org", "@type": "Product", "name": "x"}}}
        result = guardrail_check_node(state)

        assert result["guardrail_status"] == "failed"
        assert len(result["guardrail_violations"]) == 2
        check_types = {v["check_type"] for v in result["guardrail_violations"]}
        assert check_types == {"pii", "tone"}

    def test_passes_when_both_passes_are_clean(self, monkeypatch):
        import guardrails as guardrails_module

        monkeypatch.setattr(guardrails_module, "run_deterministic_checks", lambda schema: [])
        monkeypatch.setattr(guardrails_module, "run_llm_judge", lambda schema, state: [])

        state = {"generated_schema": {"jsonld": {"@context": "https://schema.org", "@type": "Product", "name": "x"}}}
        result = guardrail_check_node(state)

        assert result["guardrail_status"] == "passed"
        assert result["guardrail_violations"] == []
