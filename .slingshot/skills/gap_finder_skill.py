"""
Gap Finder Skill — Deterministic coverage map building.
The LLM is ONLY called to generate natural-language fill suggestions for identified gaps.
"""
from typing import Optional


# ── Conversational intent checklist ──
# Each intent defines what fields/data satisfies it
INTENT_CHECKLIST = {
    "weather_suitability": {
        "description": "Can I wear this in rain/cold/heat?",
        "satisfied_by": [
            ("review_insights", "weather_mentions"),     # non-empty list
            ("review_insights", "wear_contexts"),        # contains weather-related contexts
            ("migrated_fields", "material"),              # weather-related material (DWR, waterproof)
        ],
        "weather_keywords": ["rain", "snow", "wind", "cold", "heat", "waterproof", "DWR", "water-resistant"],
        "severity_if_missing": "moderate",
    },
    "occasion_context": {
        "description": "Is this for work/hiking/date night/everyday?",
        "satisfied_by": [
            ("review_insights", "wear_contexts"),        # non-empty list
            ("multimodal_tags", "_any_occasion_tag"),     # tags with category='occasion'
        ],
        "severity_if_missing": "moderate",
    },
    "body_type_fit": {
        "description": "Will this work for my body type?",
        "satisfied_by": [
            ("review_insights", "sizing_fit"),           # sizing direction exists
        ],
        "additional_check": "needs_body_context_beyond_sizing",
        "severity_if_missing": "moderate",
    },
    "care_instructions": {
        "description": "How do I wash/maintain this?",
        "satisfied_by": [
            ("migrated_fields", "care_instructions"),
        ],
        "text_keywords": ["wash", "dry clean", "iron", "hand wash", "machine wash", "tumble dry"],
        "severity_if_missing": "critical",
    },
    "styling_suggestions": {
        "description": "What do I pair this with?",
        "satisfied_by": [
            ("multimodal_tags", "_any_tag"),              # having style tags implies some styling context
        ],
        "text_keywords": ["pair with", "style with", "goes with", "wear with", "layer with"],
        "severity_if_missing": "nice_to_have",
    },
    "durability_longevity": {
        "description": "How long will this last?",
        "satisfied_by": [
            ("review_insights", "durability_mentions"),  # count > 0
        ],
        "severity_if_missing": "moderate",
    },
    "price_value": {
        "description": "Is this worth the money?",
        "satisfied_by": [],  # rarely covered, usually a gap
        "text_keywords": ["worth", "value", "price", "investment"],
        "severity_if_missing": "nice_to_have",
    },
    "seasonal_relevance": {
        "description": "Is this a summer/winter/transitional piece?",
        "satisfied_by": [
            ("review_insights", "weather_mentions"),
            ("multimodal_tags", "_any_season_tag"),
        ],
        "severity_if_missing": "nice_to_have",
    },
    "activity_context": {
        "description": "Can I wear this to the gym/hiking/running?",
        "satisfied_by": [
            ("review_insights", "wear_contexts"),
        ],
        "severity_if_missing": "moderate",
    },
    "comparison_context": {
        "description": "How does this compare to similar products?",
        "satisfied_by": [],  # almost never covered without explicit comparison data
        "severity_if_missing": "nice_to_have",
    },
}


class GapFinderSkill:
    """Deterministic coverage map builder.
    Checks Phase 1 outputs against the intent checklist using code logic."""

    def preprocess(
        self,
        migrated_fields: dict | None,
        review_insights: dict | None,
        multimodal_tags: list | None,
        raw_product_description: str = "",
    ) -> dict:
        """Build a coverage map by checking which intents are already satisfied.
        Pure code — no LLM needed."""

        migrated = migrated_fields or {}
        reviews = review_insights or {}
        tags = multimodal_tags or []
        combined_text = f"{raw_product_description} {migrated.get('description', '')}"

        covered = []
        gaps = []

        for intent_key, intent_spec in INTENT_CHECKLIST.items():
            is_covered = False

            # ── Check structured field satisfaction ──
            for source, field in intent_spec.get("satisfied_by", []):
                data = self._get_source_data(source, migrated, reviews, tags)
                if self._field_is_populated(data, field, tags):
                    is_covered = True
                    break

            # ── Check text keyword satisfaction ──
            if not is_covered and "text_keywords" in intent_spec:
                for kw in intent_spec["text_keywords"]:
                    if kw.lower() in combined_text.lower():
                        is_covered = True
                        break

            # ── Check weather keyword satisfaction ──
            if not is_covered and "weather_keywords" in intent_spec:
                for kw in intent_spec["weather_keywords"]:
                    if kw.lower() in combined_text.lower():
                        is_covered = True
                        break

            if is_covered:
                covered.append(intent_key)
            else:
                gaps.append({
                    "gap_type": intent_key,
                    "description": intent_spec["description"],
                    "severity": intent_spec["severity_if_missing"],
                    "suggested_fill": None,  # LLM fills this
                    "already_covered_by": None,
                })

        return {
            "covered_intents": covered,
            "gaps": gaps,
            "coverage_summary": {
                "total_intents_checked": len(INTENT_CHECKLIST),
                "covered": len(covered),
                "gaps_found": len(gaps),
            },
            "needs_llm": any(g["severity"] == "critical" for g in gaps),  # LLM only for critical gap fills
        }

    def build_llm_context(
        self, preprocessed: dict, taxonomy_context: str, memory_context: str,
        raw_product_description: str = ""
    ) -> Optional[str]:
        """Build a MINIMAL prompt. The LLM only generates suggested_fill text
        for critical and moderate gaps. It does NOT decide what is a gap."""

        critical_and_moderate = [g for g in preprocessed["gaps"] if g["severity"] in ("critical", "moderate")]

        if not critical_and_moderate:
            return None

        gap_list = "\n".join(
            f"- {g['gap_type']}: {g['description']} (severity: {g['severity']})"
            for g in critical_and_moderate
        )

        prompt = f"""The following semantic gaps were identified BY CODE (do not question them).
Your ONLY job is to write a brief, factual suggested_fill for each gap.

GAPS TO FILL:
{gap_list}

PRODUCT DESCRIPTION (for context):
{raw_product_description[:500]}

BRAND TERMINOLOGY:
{taxonomy_context}

PAST GAP CORRECTIONS:
{memory_context}

RULES:
- Each fill must be 1-2 sentences max
- Only use facts from the product description. Do NOT invent attributes.
- If you cannot fill a gap from available data, set suggested_fill to null.
- Use brand-approved vocabulary only.

Respond with ONLY valid JSON:
[{{"gap_type": "string", "suggested_fill": "string or null"}}]"""
        return prompt

    def postprocess(self, preprocessed: dict, llm_output: Optional[list] = None) -> list:
        """Merge code-identified gaps with LLM-generated fill suggestions."""

        gaps = preprocessed["gaps"]

        if llm_output:
            fill_map = {item["gap_type"]: item.get("suggested_fill") for item in llm_output}
            for gap in gaps:
                if gap["gap_type"] in fill_map:
                    gap["suggested_fill"] = fill_map[gap["gap_type"]]

        return gaps

    def get_coverage_summary(self, preprocessed: dict) -> dict:
        """Return the coverage summary for the insights panel."""
        return preprocessed["coverage_summary"]

    def _get_source_data(self, source: str, migrated: dict, reviews: dict, tags: list):
        if source == "migrated_fields":
            return migrated
        elif source == "review_insights":
            return reviews
        elif source == "multimodal_tags":
            return tags
        return {}

    def _field_is_populated(self, data, field: str, tags: list) -> bool:
        """Check if a field has meaningful data."""
        if field == "_any_tag":
            return len(tags) > 0
        if field == "_any_occasion_tag":
            return any(t.get("category") == "occasion" for t in tags)
        if field == "_any_season_tag":
            return any(t.get("category") in ("season", "weather") for t in tags)

        if isinstance(data, dict):
            val = data.get(field)
            if val is None:
                return False
            if isinstance(val, (list, dict)):
                return len(val) > 0
            if isinstance(val, (int, float)):
                return val > 0
            if isinstance(val, str):
                return len(val.strip()) > 0
        return False
