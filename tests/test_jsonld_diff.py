"""
JSON-LD Diff Skill tests — skills/jsonld_diff_skill.py.

preprocess() is the entire comparison — deterministic, no LLM — so most of
these tests exercise it directly with hand-built JSON-LD fixtures rather than
real pipeline output. build_llm_context()/postprocess() only add a short
prose gloss on top of what preprocess() already decided.
"""
from skills.jsonld_diff_skill import JsonLdDiffSkill


class TestPreprocessGating:
    def test_no_existing_jsonld_skips_llm(self):
        skill = JsonLdDiffSkill()
        assert skill.preprocess(None, {"name": "x"}) == {"needs_llm": False}

    def test_empty_dict_existing_jsonld_skips_llm(self):
        skill = JsonLdDiffSkill()
        assert skill.preprocess({}, {"name": "x"}) == {"needs_llm": False}


class TestStructuralDiff:
    def test_added_property_present_only_in_generated(self):
        skill = JsonLdDiffSkill()
        existing = {"@context": "https://schema.org", "@type": "Product", "name": "Jacket"}
        generated = {
            "@context": "https://schema.org", "@type": "Product", "name": "Jacket",
            "material": "recycled polyester",
        }
        result = skill.preprocess(existing, generated)
        assert result["added_properties"] == ["material"]
        assert result["improved_properties"] == []
        assert result["unchanged_properties"] == ["name"]

    def test_improved_property_present_in_both_with_different_value(self):
        skill = JsonLdDiffSkill()
        existing = {"name": "Jacket", "description": "A jacket."}
        generated = {"name": "Jacket", "description": "A waterproof jacket built for the trail."}
        result = skill.preprocess(existing, generated)
        assert result["improved_properties"] == ["description"]
        assert result["unchanged_properties"] == ["name"]

    def test_unchanged_property_identical_value(self):
        skill = JsonLdDiffSkill()
        existing = {"name": "Jacket", "color": "Forest Green"}
        generated = {"name": "Jacket", "color": "Forest Green"}
        result = skill.preprocess(existing, generated)
        assert result["unchanged_properties"] == ["color", "name"]
        assert result["improved_properties"] == []
        assert result["added_properties"] == []

    def test_not_carried_over_property_present_only_in_existing(self):
        skill = JsonLdDiffSkill()
        existing = {"name": "Jacket", "sku": "ABC-123"}
        generated = {"name": "Jacket"}
        result = skill.preprocess(existing, generated)
        assert result["not_carried_over_properties"] == ["sku"]

    def test_context_and_type_are_never_counted_as_properties(self):
        skill = JsonLdDiffSkill()
        existing = {"@context": "https://schema.org", "@type": "Product"}
        generated = {"@context": "https://schema.org", "@type": "Product", "name": "Jacket"}
        result = skill.preprocess(existing, generated)
        assert result["existing_property_count"] == 0
        assert result["generated_property_count"] == 1
        assert result["added_properties"] == ["name"]

    def test_additional_property_entries_are_flattened_by_name(self):
        """additionalProperty is a list wrapper — each named entry inside it
        (e.g. "occasionContext") is the actual unit compared, not the list
        itself, so a merchandiser sees "occasionContext improved", not
        "additionalProperty changed"."""
        skill = JsonLdDiffSkill()
        existing = {
            "name": "Jacket",
            "additionalProperty": [
                {"@type": "PropertyValue", "name": "occasionContext", "value": ["travel"]},
            ],
        }
        generated = {
            "name": "Jacket",
            "additionalProperty": [
                {"@type": "PropertyValue", "name": "occasionContext", "value": ["travel", "commuting"]},
                {"@type": "PropertyValue", "name": "aestheticTags", "value": ["minimalist"]},
            ],
        }
        result = skill.preprocess(existing, generated)
        assert result["added_properties"] == ["aestheticTags"]
        assert result["improved_properties"] == ["occasionContext"]
        assert "additionalProperty" not in (
            result["added_properties"] + result["improved_properties"] + result["unchanged_properties"]
        )

    def test_list_value_reordering_is_not_treated_as_improved(self):
        """Two schemas built by different systems can list the same array
        values in a different order — that's not a real content change."""
        skill = JsonLdDiffSkill()
        existing = {
            "additionalProperty": [
                {"name": "occasionContext", "value": ["travel", "commuting"]},
            ],
        }
        generated = {
            "additionalProperty": [
                {"name": "occasionContext", "value": ["commuting", "travel"]},
            ],
        }
        result = skill.preprocess(existing, generated)
        assert result["unchanged_properties"] == ["occasionContext"]
        assert result["improved_properties"] == []

    def test_property_counts_reflect_flattened_properties(self):
        skill = JsonLdDiffSkill()
        existing = {
            "name": "Jacket",
            "color": "Green",
            "additionalProperty": [{"name": "sizingGuidance", "value": "True to size."}],
        }
        generated = {
            "name": "Jacket",
            "color": "Forest Green",
            "material": "recycled polyester",
            "additionalProperty": [
                {"name": "sizingGuidance", "value": "True to size."},
                {"name": "aestheticTags", "value": ["minimalist"]},
            ],
        }
        result = skill.preprocess(existing, generated)
        assert result["existing_property_count"] == 3  # name, color, sizingGuidance
        assert result["generated_property_count"] == 5  # name, color, material, sizingGuidance, aestheticTags


class TestBuildLlmContext:
    def test_returns_none_when_no_comparison_needed(self):
        skill = JsonLdDiffSkill()
        assert skill.build_llm_context({"needs_llm": False}) is None

    def test_prompt_references_the_diff_data(self):
        skill = JsonLdDiffSkill()
        preprocessed = skill.preprocess({"name": "Jacket"}, {"name": "Jacket", "material": "recycled polyester"})
        prompt = skill.build_llm_context(preprocessed)
        assert "material" in prompt
        assert "1" in prompt  # existing_property_count
        assert "2" in prompt  # generated_property_count


class TestPostprocess:
    def test_no_comparison_case(self):
        skill = JsonLdDiffSkill()
        assert skill.postprocess({"needs_llm": False}) == {"has_comparison": False}

    def test_llm_explanation_is_used_when_present(self):
        skill = JsonLdDiffSkill()
        preprocessed = skill.preprocess({"name": "Jacket"}, {"name": "Jacket", "material": "recycled polyester"})
        result = skill.postprocess(preprocessed, "This adds material detail AI search engines can match on.")
        assert result["has_comparison"] is True
        assert result["explanation"] == "This adds material detail AI search engines can match on."
        assert result["added_properties"] == ["material"]

    def test_fallback_explanation_when_llm_unavailable(self):
        """No LLM output (call_llm returned None) — postprocess must still
        ship a correct, non-empty explanation built from the same counts
        already computed, same safety-net philosophy as every other skill's
        postprocess() (e.g. schema_synthesis_skill.py's description fallback)."""
        skill = JsonLdDiffSkill()
        preprocessed = skill.preprocess({"name": "Jacket"}, {"name": "Jacket", "material": "recycled polyester"})
        result = skill.postprocess(preprocessed, None)
        assert result["has_comparison"] is True
        assert result["explanation"]
        assert "1" in result["explanation"]  # 1 added property
