"""
api/main.py's cross-referencing helpers and the /api/approve endpoint's
handling of AI-inferred content decisions.

_annotate_gaps_with_filled_status() cross-references each semantic gap
against generated_schema.jsonld.additionalProperty so the Workbench screen
(Screen 2) can distinguish a gap Schema Synthesis already filled from one
still needing attention. _build_ai_inferred_fields() does the same
cross-reference, projected into the shape Control Room's (Screen 3)
"AI-inferred content" section needs. Both are unit-tested directly (rather
than through a TestClient/HTTP round trip) since the logic itself is pure.

approve_run_endpoint()'s inferred_decisions handling is tested by calling
the endpoint function directly against a real (isolated, per-test) SQLite
DB — the same "call the function, not the HTTP layer" convention
tests/test_pipeline.py's e2e group already uses for human_review_node.
"""
import pytest
from fastapi import HTTPException

import db
from api.main import ApproveRequest, _annotate_gaps_with_filled_status, _build_ai_inferred_fields, approve_run_endpoint, get_run_endpoint


def _gap(gap_type: str, severity: str = "critical", suggested_fill: str | None = "some fill") -> dict:
    return {
        "gap_type": gap_type, "description": "d", "severity": severity,
        "suggested_fill": suggested_fill, "already_covered_by": None,
    }


def _run(gaps: list[dict], additional_property: list[dict] | None = None) -> dict:
    return {
        "semantic_gaps": gaps,
        "generated_schema": {
            "jsonld": {
                "@context": "https://schema.org", "@type": "Product",
                "additionalProperty": additional_property or [],
            },
        },
    }


def test_alp_jkt_001_care_instructions_filled_body_type_fit_unfilled():
    """Task's own test scenario: careInstructions gap should show as
    filled (it's in additionalProperty with a real suggested_fill);
    body_type_fit should show as unfilled (no bodyTypeFit in the schema)."""
    run = _run(
        gaps=[
            _gap("care_instructions", severity="critical", suggested_fill="Hand wash cold, hang dry."),
            _gap("body_type_fit", severity="moderate", suggested_fill=None),
        ],
        additional_property=[
            {"@type": "PropertyValue", "name": "careInstructions", "value": "Hand wash cold, hang dry."},
            {"@type": "PropertyValue", "name": "weatherSuitability", "value": ["rain"]},
        ],
    )

    result = _annotate_gaps_with_filled_status(run)
    gaps_by_type = {g["gap_type"]: g for g in result["semantic_gaps"]}

    assert gaps_by_type["care_instructions"]["filled"] is True
    assert gaps_by_type["body_type_fit"]["filled"] is False


def test_gap_type_with_no_property_mapping_never_filled():
    """weather_suitability has no entry in _gap_type_to_property() at all —
    it can never be "filled" by this cross-reference, even if a
    weatherSuitability property happens to exist in additionalProperty
    (that property is populated by review_insights directly, not by a gap
    fill — see schema_synthesis_skill.py)."""
    run = _run(
        gaps=[_gap("weather_suitability", suggested_fill="rain, wind")],
        additional_property=[{"@type": "PropertyValue", "name": "weatherSuitability", "value": ["rain"]}],
    )

    result = _annotate_gaps_with_filled_status(run)

    assert result["semantic_gaps"][0]["filled"] is False


def test_property_present_but_no_suggested_fill_not_filled():
    """Property name matches, but suggested_fill is null — per spec, BOTH
    conditions must hold, not just property presence."""
    run = _run(
        gaps=[_gap("care_instructions", suggested_fill=None)],
        additional_property=[{"@type": "PropertyValue", "name": "careInstructions", "value": "x"}],
    )

    result = _annotate_gaps_with_filled_status(run)

    assert result["semantic_gaps"][0]["filled"] is False


def test_suggested_fill_present_but_property_missing_not_filled():
    """Gap has a suggested_fill, but the property never actually made it
    into additionalProperty — still not filled."""
    run = _run(
        gaps=[_gap("care_instructions", suggested_fill="Hand wash cold.")],
        additional_property=[],
    )

    result = _annotate_gaps_with_filled_status(run)

    assert result["semantic_gaps"][0]["filled"] is False


def test_empty_gaps_returns_run_unchanged():
    run = _run(gaps=[])
    result = _annotate_gaps_with_filled_status(run)
    assert result["semantic_gaps"] == []


def test_missing_generated_schema_does_not_crash():
    """A run that hasn't reached schema_synthesis yet (generated_schema is
    None) must still return safely — everything unfilled, no crash."""
    run = {"semantic_gaps": [_gap("care_instructions")], "generated_schema": None}

    result = _annotate_gaps_with_filled_status(run)

    assert result["semantic_gaps"][0]["filled"] is False


class TestBuildAiInferredFields:
    """Feeds Control Room's "AI-inferred content" section — every
    additionalProperty entry that exists only because an LLM inferred it,
    surfaced regardless of guardrail outcome."""

    def test_alp_jkt_001_care_instructions_surfaced_as_ai_inferred(self):
        """Task's own test scenario."""
        run = _run(
            gaps=[
                _gap("care_instructions", suggested_fill="Hand wash cold, hang dry."),
                _gap("body_type_fit", suggested_fill=None),
            ],
            additional_property=[
                {"@type": "PropertyValue", "name": "careInstructions", "value": "Hand wash cold, hang dry."},
            ],
        )

        fields = _build_ai_inferred_fields(run)

        assert len(fields) == 1
        assert fields[0] == {
            "gap_type": "care_instructions", "property_name": "careInstructions",
            "value": "Hand wash cold, hang dry.", "source": "ai_inferred", "verified": False,
        }

    def test_value_reflects_current_schema_not_stale_suggested_fill(self):
        """self_correct_node can rewrite additionalProperty text after
        Schema Synthesis first wrote it (e.g. stripping PII/profanity) — the
        surfaced `value` must be what's actually in the schema now, not the
        gap's original suggested_fill."""
        run = _run(
            gaps=[_gap("care_instructions", suggested_fill="ORIGINAL AI text")],
            additional_property=[
                {"@type": "PropertyValue", "name": "careInstructions", "value": "CORRECTED text after self-correct"},
            ],
        )

        fields = _build_ai_inferred_fields(run)

        assert fields[0]["value"] == "CORRECTED text after self-correct"

    def test_gap_without_suggested_fill_excluded(self):
        run = _run(
            gaps=[_gap("care_instructions", suggested_fill=None)],
            additional_property=[{"@type": "PropertyValue", "name": "careInstructions", "value": "x"}],
        )

        assert _build_ai_inferred_fields(run) == []

    def test_gap_type_with_no_property_mapping_excluded(self):
        run = _run(
            gaps=[_gap("weather_suitability", suggested_fill="rain")],
            additional_property=[{"@type": "PropertyValue", "name": "weatherSuitability", "value": ["rain"]}],
        )

        assert _build_ai_inferred_fields(run) == []

    def test_property_not_in_schema_excluded(self):
        run = _run(gaps=[_gap("care_instructions", suggested_fill="x")], additional_property=[])
        assert _build_ai_inferred_fields(run) == []

    def test_empty_gaps_returns_empty_list(self):
        assert _build_ai_inferred_fields(_run(gaps=[])) == []


def _seed_run(product_id: str = "ALP-JKT-001") -> str:
    """Persists a real product + enrichment run with one AI-inferred field
    (careInstructions) and returns the run_id — the shared setup for every
    approve_run_endpoint test below."""
    db.save_product({"product_id": product_id, "brand": "TrailCo", "category": "outerwear/jackets"})
    state = {
        "product_id": product_id,
        "semantic_gaps": [
            {
                "gap_type": "care_instructions", "description": "How do I wash/maintain this?",
                "severity": "critical", "suggested_fill": "Hand wash cold, hang dry.", "already_covered_by": None,
            },
        ],
        "generated_schema": {
            "jsonld": {
                "@context": "https://schema.org", "@type": "Product", "name": "Alpine Jacket",
                "additionalProperty": [
                    {"@type": "PropertyValue", "name": "careInstructions", "value": "Hand wash cold, hang dry."},
                    {"@type": "PropertyValue", "name": "weatherSuitability", "value": ["rain"]},
                ],
            },
            "schema_version": "1.0", "properties_mapped": 2, "gaps_filled": 1, "gaps_unfilled": 0, "is_valid": True,
        },
        "guardrail_status": "passed",
        "guardrail_violations": [],
        "retry_count": 0,
    }
    run_id = db.save_enrichment_run(product_id, state)
    assert run_id is not None
    return run_id


class TestApproveEndpointInferredDecisions:
    def test_removed_strips_property_from_approved_schema(self, isolated_db):
        """Like a violation edit, "removed" content lives in
        latest_approval.approved_schema — generated_schema itself (the
        original, pre-decision output) is untouched, same as
        ControlRoomScreen.tsx's finalJsonld() fallback chain expects."""
        run_id = _seed_run()

        result = approve_run_endpoint(run_id, ApproveRequest(
            decision="approved", edits=[], inferred_decisions={"careInstructions": "removed"},
        ))

        approved_props = result["latest_approval"]["approved_schema"]["jsonld"]["additionalProperty"]
        prop_names = {p["name"] for p in approved_props}
        assert "careInstructions" not in prop_names
        assert "weatherSuitability" in prop_names  # untouched

        original_prop_names = {p["name"] for p in result["generated_schema"]["jsonld"]["additionalProperty"]}
        assert "careInstructions" in original_prop_names  # original output is never mutated

    def test_confirmed_leaves_schema_unchanged_but_persists_decision(self, isolated_db):
        run_id = _seed_run()
        original_jsonld = db.get_run(run_id)["generated_schema"]["jsonld"]

        result = approve_run_endpoint(run_id, ApproveRequest(
            decision="approved", edits=[], inferred_decisions={"careInstructions": "confirmed"},
        ))

        assert result["generated_schema"]["jsonld"] == original_jsonld
        assert result["latest_approval"]["inferred_decisions"] == {"careInstructions": "confirmed"}

    def test_edited_uses_the_normal_edits_mechanism(self, isolated_db):
        """"edited" itself triggers no special schema handling — the actual
        content change flows through the same `edits`/field_path mechanism
        a violation fix uses; inferred_decisions just records that this is
        what happened to careInstructions specifically."""
        run_id = _seed_run()

        result = approve_run_endpoint(run_id, ApproveRequest(
            decision="override",
            edits=[{
                "field_path": "$.additionalProperty[0].value",
                "corrected": "Machine wash cold, tumble dry low.",
                "check_type": "ai_inferred",
            }],
            inferred_decisions={"careInstructions": "edited"},
        ))

        approved_props = result["latest_approval"]["approved_schema"]["jsonld"]["additionalProperty"]
        care_prop = next(p for p in approved_props if p["name"] == "careInstructions")
        assert care_prop["value"] == "Machine wash cold, tumble dry low."
        assert result["latest_approval"]["inferred_decisions"] == {"careInstructions": "edited"}

    def test_invalid_decision_value_rejected(self, isolated_db):
        run_id = _seed_run()

        with pytest.raises(HTTPException) as exc_info:
            approve_run_endpoint(run_id, ApproveRequest(
                decision="approved", edits=[], inferred_decisions={"careInstructions": "not_a_real_decision"},
            ))

        assert exc_info.value.status_code == 400

    def test_no_inferred_decisions_behaves_exactly_as_before(self, isolated_db):
        """Approving with no inferred_decisions at all (the pre-existing
        behavior, before this feature) must still work — the field just
        stays whatever Schema Synthesis wrote."""
        run_id = _seed_run()

        result = approve_run_endpoint(run_id, ApproveRequest(decision="approved", edits=[]))

        prop_names = {p["name"] for p in result["generated_schema"]["jsonld"]["additionalProperty"]}
        assert "careInstructions" in prop_names
        assert result["latest_approval"]["inferred_decisions"] is None


class TestGetRunEndpointAiInferredFields:
    def test_alp_jkt_001_care_instructions_in_response(self, isolated_db):
        run_id = _seed_run()

        result = get_run_endpoint(run_id)

        assert len(result["ai_inferred_fields"]) == 1
        assert result["ai_inferred_fields"][0]["property_name"] == "careInstructions"
        assert result["ai_inferred_fields"][0]["verified"] is False
