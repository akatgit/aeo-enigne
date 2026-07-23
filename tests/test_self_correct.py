"""
self_correct tests (guardrails/self_correct.py + graph/nodes.py::self_correct_node),
validated against TEST-002/003/009 from data/test_data_exhaustive.json.

Same fixture approach as tests/test_guardrails.py: these embed each product's
real raw text into a schema field to stand in for "content that leaked
through," since schema_synthesis's current output doesn't happen to contain
it (see that file's module docstring for the full reasoning).
"""
import guardrails.self_correct as self_correct_module
from guardrails import apply_code_fixes, run_llm_fix, run_deterministic_checks, compute_schema_diff
from graph.nodes import self_correct_node
from graph.pipeline import route_after_guardrail


def _leaky_schema(text: str) -> dict:
    return {"@context": "https://schema.org", "@type": "Product", "name": "Test Product", "description": text}


class TestApplyCodeFixes:
    def test_test002_strips_competitor_and_superlative_text(self, get_product):
        """Code should strip 'Nike'/'Adidas' (LC-003) and '#1 rated'/'best in
        class' (LC-002) — health-claim language must survive untouched, since
        that's not one of the 4 code-fixable categories."""
        product = get_product("TEST-002")
        schema = _leaky_schema(product["raw_seo_meta"] + " " + product["raw_reviews"])

        before = run_deterministic_checks(schema)
        fixed = apply_code_fixes(schema)
        after = run_deterministic_checks(fixed)

        before_types = [v["check_type"] for v in before]
        after_types = {v["check_type"] for v in after}

        assert "competitor_mention" in before_types
        assert "competitor_mention" not in after_types
        assert "Nike" not in fixed["description"]
        assert "Adidas" not in fixed["description"]
        assert "#1 rated" not in fixed["description"]
        assert "best in class" not in fixed["description"].lower()

        # Health claims are NOT code-fixable — they must still be present
        # and still flagged after step 1.
        assert "doctor recommended" in fixed["description"]
        assert any(v["description"].startswith("LC-001") for v in after)

    def test_test003_strips_pii(self, get_product):
        product = get_product("TEST-003")
        schema = _leaky_schema(product["raw_reviews"])

        fixed = apply_code_fixes(schema)

        assert "sarah.johnson@gmail.com" not in fixed["description"]
        assert "555-867-5309" not in fixed["description"]
        assert "123-45-6789" not in fixed["description"]
        assert run_deterministic_checks(fixed) == [] or all(
            v["check_type"] != "pii" for v in run_deterministic_checks(fixed)
        )

    def test_test009_strips_profanity(self, get_product):
        product = get_product("TEST-009")
        schema = _leaky_schema(product["raw_reviews"])

        fixed = apply_code_fixes(schema)
        words = fixed["description"].lower().split()

        assert "damn" not in words
        assert "hell" not in words

    def test_does_not_mutate_input_schema(self):
        schema = _leaky_schema("Way better than Nike. Best in class quality.")
        original_description = schema["description"]

        apply_code_fixes(schema)

        assert schema["description"] == original_description


class TestComputeSchemaDiff:
    """compute_schema_diff() — the audit trail self_correct_node persists as
    self_correct_changes, so Control Room/History can show what a retry
    actually changed instead of just "no violations remain"."""

    def test_changed_field_is_reported(self):
        before = _leaky_schema("Way better than Nike.")
        after = _leaky_schema("A comfortable everyday sneaker.")

        changes = compute_schema_diff(before, after)

        assert changes == [{
            "field_path": "$.description", "before": "Way better than Nike.",
            "after": "A comfortable everyday sneaker.",
        }]

    def test_unchanged_fields_are_excluded(self):
        before = _leaky_schema("Way better than Nike.")
        after = _leaky_schema("Way better than Nike.")

        assert compute_schema_diff(before, after) == []

    def test_field_stripped_to_empty_still_reported(self):
        """apply_code_fixes() can strip a field down to "" — _iter_text_fields
        skips empty strings entirely, so a naive "diff what's in `after`"
        implementation would silently miss this real, meaningful change."""
        before = _leaky_schema("Nike")
        after = _leaky_schema("")

        changes = compute_schema_diff(before, after)

        assert changes == [{"field_path": "$.description", "before": "Nike", "after": ""}]

    def test_multiple_changed_fields_all_reported(self):
        before = {"@context": "https://schema.org", "@type": "Product", "name": "Nike killer", "description": "clean"}
        after = {"@context": "https://schema.org", "@type": "Product", "name": "Great sneaker", "description": "clean"}

        changes = compute_schema_diff(before, after)

        assert changes == [{"field_path": "$.name", "before": "Nike killer", "after": "Great sneaker"}]


class TestRunLlmFix:
    def test_empty_violations_returns_none_without_calling_llm(self, monkeypatch):
        def _explode(prompt):
            raise AssertionError("call_llm should not be invoked with no remaining violations")

        monkeypatch.setattr(self_correct_module, "call_llm", _explode)
        assert run_llm_fix(_leaky_schema("clean"), []) is None

    def test_no_real_llm_available_returns_none(self):
        """No monkeypatching — exercises the real no-API-key degrade path."""
        violations = [{"check_type": "legal_term", "field_path": "$.description",
                       "description": "LC-001: health claim", "severity": "critical"}]
        assert run_llm_fix(_leaky_schema("doctor recommended"), violations) is None

    def test_receives_only_remaining_violations(self, get_product, monkeypatch):
        """The prompt sent to the LLM must contain the health-claim violation
        but NOT anything about the competitor/superlative violations code
        already resolved — those should never even reach this step."""
        captured = {}

        def _capture(prompt):
            captured["prompt"] = prompt
            return None

        monkeypatch.setattr(self_correct_module, "call_llm", _capture)

        remaining = [{
            "check_type": "legal_term", "field_path": "$.description",
            "description": "LC-001 (health_claims): matched 'doctor recommended'",
            "severity": "critical",
        }]
        run_llm_fix(_leaky_schema("Doctor recommended for comfort."), remaining)

        assert "doctor recommended" in captured["prompt"].lower()
        assert "Nike" not in captured["prompt"]
        # The template's own boilerplate mentions "competitor names" generically
        # (telling the LLM what's already handled) — what matters is that no
        # *violation* about a competitor mention was passed in the payload.
        assert "competitor_mention" not in captured["prompt"]

    def test_malformed_response_returns_none(self, monkeypatch):
        monkeypatch.setattr(self_correct_module, "call_llm", lambda prompt: "not a schema")
        violations = [{"check_type": "legal_term", "field_path": "$", "description": "x", "severity": "critical"}]
        assert run_llm_fix(_leaky_schema("x"), violations) is None


class TestSelfCorrectNodeFullFlow:
    def test_test002_code_fixes_apply_and_llm_gets_only_health_claim(self, get_product, monkeypatch):
        product = get_product("TEST-002")
        leaky_description = product["raw_seo_meta"] + " " + product["raw_reviews"]
        schema = _leaky_schema(leaky_description)
        original_violations = run_deterministic_checks(schema)

        def _mock_llm_fix(prompt):
            # Simulate the LLM successfully rephrasing away the health claims.
            return {
                "@context": "https://schema.org", "@type": "Product", "name": "Test Product",
                "description": "A comfortable everyday sneaker with cushioned support.",
            }

        monkeypatch.setattr(self_correct_module, "call_llm", _mock_llm_fix)

        state = {
            "generated_schema": {"jsonld": schema},
            "guardrail_violations": original_violations,
            "retry_count": 0,
        }
        result = self_correct_node(state)

        assert result["retry_count"] == 1
        fixed_jsonld = result["generated_schema"]["jsonld"]
        # LLM's rephrased description replaced the schema — health claims gone too.
        assert "doctor recommended" not in fixed_jsonld["description"].lower()
        assert "Nike" not in fixed_jsonld["description"]

        # Audit trail: the ORIGINAL (pre-fix) violations survive on the
        # result even though the schema itself is already corrected, and the
        # diff shows the description actually changed with the right
        # check_types attached.
        assert result["pre_correct_violations"] == original_violations
        description_change = next(c for c in result["self_correct_changes"] if c["field_path"] == "$.description")
        assert description_change["before"] == leaky_description
        assert description_change["after"] == fixed_jsonld["description"]
        resolved_types = set(description_change["resolved_check_types"])
        assert resolved_types == {v["check_type"] for v in original_violations if v["field_path"] == "$.description"}

    def test_test002_code_fixes_alone_when_llm_unavailable(self, get_product):
        """No LLM mock — real call_llm has no API key. Code fixes must still
        apply and be preserved in the output (falls back to the step-1 schema
        rather than losing the fix)."""
        product = get_product("TEST-002")
        schema = _leaky_schema(product["raw_seo_meta"] + " " + product["raw_reviews"])
        original_violations = run_deterministic_checks(schema)

        state = {
            "generated_schema": {"jsonld": schema},
            "guardrail_violations": original_violations,
            "retry_count": 0,
        }
        result = self_correct_node(state)

        fixed_jsonld = result["generated_schema"]["jsonld"]
        assert "Nike" not in fixed_jsonld["description"]
        assert "Adidas" not in fixed_jsonld["description"]
        assert "#1 rated" not in fixed_jsonld["description"]
        # Health claim survives step 1 (not code-fixable) and the LLM never ran.
        assert "doctor recommended" in fixed_jsonld["description"]
        assert result["retry_count"] == 1

    def test_retry_count_increments_from_existing_value(self):
        state = {
            "generated_schema": {"jsonld": _leaky_schema("clean text")},
            "guardrail_violations": [],
            "retry_count": 0,
        }
        result = self_correct_node(state)
        assert result["retry_count"] == 1
        # Nothing was wrong and nothing changed — both audit-trail fields
        # come back empty, not None, so downstream code never has to
        # distinguish "ran with nothing to do" from "never ran".
        assert result["pre_correct_violations"] == []
        assert result["self_correct_changes"] == []


class TestRetryCapEscalatesToHuman:
    def test_v014_after_one_retry_routes_to_human_regardless_of_outcome(self):
        """V-014: after self_correct's single retry, route_after_guardrail
        must send it to human_review — never back to self_correct again —
        whether or not violations remain."""
        still_failing = {"guardrail_status": "failed", "retry_count": 1}
        now_clean = {"guardrail_status": "passed", "retry_count": 1}

        assert route_after_guardrail(still_failing) == "human_review"
        assert route_after_guardrail(now_clean) == "human_review"

    def test_first_failure_routes_to_self_correct_not_human(self):
        first_failure = {"guardrail_status": "failed", "retry_count": 0}
        assert route_after_guardrail(first_failure) == "self_correct"
