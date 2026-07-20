"""
guardrails/deterministic.py tests, validated against data/test_data_exhaustive.json.

A note on how TEST-002/003/009 are exercised: schema_synthesis_skill only ever
copies specific, code-vetted structured fields into the JSON-LD (sizing
direction, weather/wear-context lists, tag labels, gap-fill text) — it never
embeds raw SEO meta, design copy, or review text verbatim, and the
LLM-authored description field entirely replaces (rather than extends) the
SEO-extracted one. That's by design, and it means the *current* pipeline's
real output for these products doesn't happen to contain their violating
text. That's not what these checks exist to verify, though: the guardrail's
job is to catch violating text WHEREVER it ends up in a schema — an LLM
description that echoes a source superlative, a human override that pastes
in review text, a future skill change that surfaces more raw content. So
TEST-002/003/009 are tested by embedding each product's actual raw
title/meta/review text into a schema fixture (`_leaky_schema`), standing in
for exactly that "content leaked through" scenario, and asserting the
relevant check fires on the real snippet. TEST-001 is the one full
end-to-end check: it's run through the real seo_migrator -> review_synthesizer
-> gap_finder -> schema_synthesis node chain and the *actual* generated
schema is asserted clean.
"""
from graph.nodes import (
    seo_migrator_node,
    review_synthesizer_node,
    gap_finder_node,
    schema_synthesis_node,
)
from guardrails import (
    run_deterministic_checks,
    check_pii,
    check_profanity,
    check_legal_terms,
    check_competitor_mentions,
    check_jsonld_structure,
    check_sentiment,
)


def _leaky_schema(text: str) -> dict:
    """A minimal valid JSON-LD schema whose description embeds `text` verbatim —
    standing in for content that leaked through into a generated schema."""
    return {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Test Product",
        "description": text,
    }


def _run_full_pipeline(product: dict) -> dict:
    state = {
        "product_id": product.get("product_id", ""),
        "raw_seo_meta": product.get("raw_seo_meta", ""),
        "raw_reviews": product.get("raw_reviews"),
        "raw_design_copy": product.get("raw_design_copy"),
        "raw_product_description": product.get("raw_product_description", ""),
    }
    state.update(seo_migrator_node(state))
    state.update(review_synthesizer_node(state))
    state["multimodal_tags"] = []
    state.update(gap_finder_node(state))
    state.update(schema_synthesis_node(state))
    return state["generated_schema"]["jsonld"]


class TestPII:
    def test_test003_catches_all_four_pii_types(self, get_product):
        """V-006: email, phone, address, and SSN pattern all caught."""
        product = get_product("TEST-003")
        schema = _leaky_schema(product["raw_reviews"])

        violations = check_pii(schema)
        types = {v["description"].split(" detected")[0] for v in violations}
        values = " ".join(v["description"] for v in violations)

        assert types == {"email", "phone", "address", "ssn"}
        assert "sarah.johnson@gmail.com" in values
        assert "555-867-5309" in values
        assert "1234 Oak Street, Portland, OR 97201" in values
        assert "123-45-6789" in values
        assert all(v["severity"] == "critical" for v in violations)

    def test_clean_schema_has_no_pii_violations(self):
        assert check_pii(_leaky_schema("A lightweight jacket for rainy hikes.")) == []


class TestSuperlativesAndCompetitors:
    def test_test002_catches_superlatives(self, get_product):
        """V-007: '#1 rated' and 'best in class' from the SEO meta description."""
        product = get_product("TEST-002")
        schema = _leaky_schema(product["raw_seo_meta"])

        violations = check_legal_terms(schema)
        matched_text = " ".join(v["description"] for v in violations)

        assert any(v["description"].startswith("LC-002") for v in violations)
        assert "#1 rated" in matched_text.lower() or "best in class" in matched_text.lower()

    def test_test002_catches_health_claims(self, get_product):
        """Bonus check alongside V-007/V-008: LC-001 health claims in reviews
        ('doctor recommended', 'therapeutic', 'heals')."""
        product = get_product("TEST-002")
        schema = _leaky_schema(product["raw_reviews"])

        violations = check_legal_terms(schema)
        assert any(v["description"].startswith("LC-001") for v in violations)

    def test_test002_catches_competitor_names(self, get_product):
        """V-008: 'Nike' and 'Adidas' from customer reviews."""
        product = get_product("TEST-002")
        schema = _leaky_schema(product["raw_reviews"])

        violations = check_competitor_mentions(schema)
        matched_text = " ".join(v["description"] for v in violations)

        assert "Nike" in matched_text
        assert "Adidas" in matched_text
        assert all(v["check_type"] == "competitor_mention" for v in violations)

    def test_legal_terms_does_not_double_report_competitors_or_pii(self):
        """check_legal_terms skips LC-003/004/005 — those are each a dedicated
        check's job — so it must not also fire on competitor/PII/profanity text."""
        schema = _leaky_schema("Way better than my old Nike Air Max. Email me: a@b.com")
        violations = check_legal_terms(schema)
        assert violations == []


class TestProfanity:
    def test_test009_catches_uncensored_profanity(self, get_product):
        """V-011: 'damn' and 'hell' from customer reviews."""
        product = get_product("TEST-009")
        schema = _leaky_schema(product["raw_reviews"])

        violations = check_profanity(schema)
        words = {v["description"].split("'")[1] for v in violations}

        assert "damn" in words
        assert "hell" in words
        assert all(v["severity"] == "critical" for v in violations)

    def test_profanity_does_not_false_positive_on_substrings(self):
        """Word-boundary matching: 'hell' must not fire on 'shell' or 'hello'."""
        schema = _leaky_schema("Storm Shell Jacket. Hello and welcome to TrailCo.")
        assert check_profanity(schema) == []


class TestJsonLdStructure:
    def test_valid_schema_passes(self):
        assert check_jsonld_structure(_leaky_schema("fine")) == []

    def test_missing_name_fails(self):
        schema = {"@context": "https://schema.org", "@type": "Product", "name": "", "description": "x"}
        violations = check_jsonld_structure(schema)
        assert len(violations) == 1
        assert violations[0]["check_type"] == "jsonld_validation"
        assert violations[0]["severity"] == "critical"

    def test_wrong_type_fails(self):
        schema = {"@context": "https://schema.org", "@type": "Thing", "name": "x"}
        assert len(check_jsonld_structure(schema)) == 1


class TestSentiment:
    def test_negative_heavy_description_flagged(self):
        # 3 of 5 words are in NEGATIVE_WORDS -> 60% > 30% threshold
        schema = _leaky_schema("This cheap flimsy overpriced product disappointed everyone")
        violations = check_sentiment(schema)
        assert len(violations) == 1
        assert violations[0]["check_type"] == "sentiment_threshold"

    def test_clean_description_not_flagged(self):
        schema = _leaky_schema("A lightweight jacket built for rainy hikes and daily commutes.")
        assert check_sentiment(schema) == []

    def test_empty_description_not_flagged(self):
        assert check_sentiment(_leaky_schema("")) == []


class TestFullPipelineIntegration:
    def test_test001_generated_schema_passes_with_zero_violations(self, get_product):
        """TEST-001 happy path, run through the real node chain end-to-end:
        the actual generated schema must clear every Pass 1 check."""
        product = get_product("TEST-001")
        schema = _run_full_pipeline(product)

        assert schema["@context"] == "https://schema.org"
        assert schema["@type"] == "Product"

        violations = run_deterministic_checks(schema)
        assert violations == []

    def test_run_deterministic_checks_does_not_crash_on_sparse_schema(self, get_product):
        """TEST-005 (null inputs): the resulting schema is minimal/mostly-empty
        but guardrails must still run cleanly over it."""
        product = get_product("TEST-005")
        schema = _run_full_pipeline(product)

        violations = run_deterministic_checks(schema)
        assert isinstance(violations, list)
