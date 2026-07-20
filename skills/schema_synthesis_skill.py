"""
Schema Synthesis Skill — Template-based JSON-LD assembly.
The LLM is ONLY called to write the product description and fill critical gaps.
Everything else is deterministic mapping.

Safety net: if the LLM call fails or returns empty, postprocess() falls back
to a code-generated description ("{name}. Made from {material}. Available in
{color}.") rather than shipping a schema with an empty description field.
"""
import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class SchemaSynthesisSkill:
    """Assembles JSON-LD from node outputs using deterministic templates.
    LLM writes description text only."""

    def preprocess(
        self,
        migrated_fields: dict | None,
        review_insights: dict | None,
        multimodal_tags: list | None,
        semantic_gaps: list | None,
        product_id: str = "",
    ) -> dict:
        """Build the JSON-LD skeleton from node outputs. No LLM needed."""

        migrated = migrated_fields or {}
        reviews = review_insights or {}
        tags = multimodal_tags or []
        gaps = semantic_gaps or []

        # ── Step 1: Build the base schema ──
        schema = {
            "@context": "https://schema.org",
            "@type": "Product",
            "name": migrated.get("title", ""),
            "description": "",  # LLM writes this
            "brand": {
                "@type": "Brand",
                "name": migrated.get("brand_line", "TrailCo") or "TrailCo",
            },
        }

        # ── Step 2: Add deterministic fields ──
        if migrated.get("category"):
            schema["category"] = migrated["category"]
        if migrated.get("material"):
            schema["material"] = migrated["material"]
        if migrated.get("color"):
            schema["color"] = migrated["color"]

        # ── Step 3: Build additionalProperty array ──
        additional_props = []

        # Weather suitability (from reviews)
        weather = reviews.get("weather_mentions", [])
        if weather:
            additional_props.append({
                "@type": "PropertyValue",
                "name": "weatherSuitability",
                "value": weather,
            })

        # Occasion context (from reviews)
        occasions = reviews.get("wear_contexts", [])
        if occasions:
            additional_props.append({
                "@type": "PropertyValue",
                "name": "occasionContext",
                "value": occasions,
            })

        # Sizing guidance (from reviews)
        sizing = reviews.get("sizing_fit", {})
        if sizing.get("direction"):
            sizing_text = reviews.get("sizing_guidance_text", "")
            if not sizing_text:
                # Fallback: generate from code
                sizing_text = self._generate_sizing_text(sizing)

            additional_props.append({
                "@type": "PropertyValue",
                "name": "sizingGuidance",
                "value": sizing_text,
                "description": f"Based on {reviews.get('total_reviews_analyzed', 0)} customer reviews",
            })

        # Comfort score (from reviews)
        comfort = reviews.get("comfort_score", 0)
        if comfort > 0:
            additional_props.append({
                "@type": "PropertyValue",
                "name": "customerComfortScore",
                "value": comfort,
                "description": f"Aggregated from {reviews.get('total_reviews_analyzed', 0)} reviews",
            })

        # Aesthetic tags (from tagger)
        if tags:
            tag_labels = [t["label"] for t in tags if t.get("confidence", 0) >= 0.5]
            if tag_labels:
                additional_props.append({
                    "@type": "PropertyValue",
                    "name": "aestheticTags",
                    "value": tag_labels,
                })

        # Critical gap fills (from gap finder)
        critical_fills = [g for g in gaps if g.get("severity") == "critical" and g.get("suggested_fill")]
        for gap in critical_fills:
            prop_name = self._gap_type_to_property(gap["gap_type"])
            if prop_name:
                additional_props.append({
                    "@type": "PropertyValue",
                    "name": prop_name,
                    "value": gap["suggested_fill"],
                })

        if additional_props:
            schema["additionalProperty"] = additional_props

        # ── Step 4: Add aggregate rating ──
        avg_rating = reviews.get("average_rating", 0)
        review_count = reviews.get("total_reviews_analyzed", 0)
        if avg_rating > 0 and review_count > 0:
            schema["review"] = {
                "@type": "AggregateRating",
                "ratingValue": avg_rating,
                "reviewCount": review_count,
            }

        # ── Step 5: Count what we built ──
        properties_mapped = len([v for v in schema.values() if v]) + len(additional_props)
        gaps_filled = len(critical_fills)
        gaps_unfilled = len([g for g in gaps if g.get("severity") == "critical" and not g.get("suggested_fill")])

        return {
            "schema_skeleton": schema,
            "properties_mapped": properties_mapped,
            "gaps_filled": gaps_filled,
            "gaps_unfilled": gaps_unfilled,
            "needs_llm": True,  # always need LLM for description writing
            "_source_data": {
                "migrated": migrated,
                "reviews": reviews,
                "tags": tags,
                "gaps": gaps,
            },
        }

    def build_llm_context(
        self, preprocessed: dict, schema_examples: str, taxonomy_context: str, memory_context: str,
        feedback: Optional[str] = None,
    ) -> str:
        """Minimal prompt. LLM writes ONLY the description field.
        The JSON-LD structure is already built by code.

        feedback is set only on a POST /api/rerun/{run_id} call (a
        merchandiser rejected the previous run and typed a reason) — see
        graph/pipeline.py's AEOState docstring. When present it's surfaced
        as its own block the rules explicitly point back to, rather than
        just prepended, so the LLM treats it as a correction to apply, not
        incidental context to weigh against everything else."""

        skeleton = preprocessed["schema_skeleton"]
        source = preprocessed["_source_data"]

        feedback_block = (
            f"\nPREVIOUS DESCRIPTION REJECTED — FEEDBACK: {feedback}\n"
            "Address this feedback directly in the new description; treat it as a "
            "correction, not just extra context.\n"
            if feedback else ""
        )

        prompt = f"""Write a 2-3 sentence product description for the JSON-LD schema below.
The schema structure is ALREADY BUILT — do not modify it. Only write the "description" field.
{feedback_block}
PRODUCT NAME: {skeleton.get('name', 'Unknown')}
CATEGORY: {skeleton.get('category', 'Unknown')}
MATERIAL: {skeleton.get('material', 'Unknown')}

SOURCE DATA FOR DESCRIPTION:
- Original description context: available in migrated fields
- Key customer praise: {source['reviews'].get('key_praise_themes', [])}
- Wear contexts: {source['reviews'].get('wear_contexts', [])}
- Style tags: {[t['label'] for t in source['tags'][:5]]}

SIMILAR APPROVED DESCRIPTIONS:
{schema_examples}

BRAND VOICE RULES:
{taxonomy_context}

PAST CORRECTIONS:
{memory_context}

RULES:
- 2-3 sentences max. Concise and factual.
- Use brand-approved vocabulary only.
- Do NOT include superlatives, health claims, or competitor mentions.
- Every claim must be traceable to the source data above.
{"- Directly address the PREVIOUS DESCRIPTION REJECTED feedback above." if feedback else ""}

Respond with ONLY the description text (no JSON, no quotes, just the text)."""
        return prompt

    def postprocess(self, preprocessed: dict, llm_description: str = "") -> dict:
        """Insert LLM-written description into the code-built skeleton.
        Validate the final schema."""

        schema = preprocessed["schema_skeleton"]

        # Insert description
        description = (llm_description or "").strip().strip('"').strip("'")

        # ── Safety net: description fallback ──
        # LLM unavailable or its call failed -> generate a basic description
        # from what code already knows, so the JSON-LD always ships with a
        # non-empty description instead of silently shipping "".
        if not description:
            description = self._generate_fallback_description(schema)
            logger.warning(
                "[SAFETY NET] schema_synthesis: LLM description unavailable; "
                "using code-generated fallback."
            )

        schema["description"] = description

        # Final validation
        is_valid = self._validate_jsonld(schema)

        return {
            "jsonld": schema,
            "schema_version": "1.0",
            "properties_mapped": preprocessed["properties_mapped"],
            "gaps_filled": preprocessed["gaps_filled"],
            "gaps_unfilled": preprocessed["gaps_unfilled"],
            "is_valid": is_valid,
        }

    def _generate_fallback_description(self, schema: dict) -> str:
        """Safety net: code-generated description when the LLM call failed
        or returned empty. Only includes the material/color clauses when
        that data actually exists — a bare "{name}." is still better than
        an empty string."""
        name = schema.get("name") or "This product"
        parts = [f"{name}."]
        if schema.get("material"):
            parts.append(f"Made from {schema['material']}.")
        if schema.get("color"):
            parts.append(f"Available in {schema['color']}.")
        return " ".join(parts)

    def _generate_sizing_text(self, sizing: dict) -> str:
        """Fallback: generate sizing text from code if LLM didn't provide it."""
        direction = sizing.get("direction", "true_to_size")
        magnitude = sizing.get("magnitude", "")

        if direction == "runs_large":
            return f"Runs {magnitude} large. Consider sizing down if between sizes."
        elif direction == "runs_small":
            return f"Runs {magnitude} small. Consider sizing up if between sizes."
        else:
            return "True to size. Order your usual size."

    def _gap_type_to_property(self, gap_type: str) -> Optional[str]:
        """Map gap types to Schema.org additionalProperty names."""
        mapping = {
            "care_instructions": "careInstructions",
            "body_type_fit": "bodyTypeFit",
            "styling_suggestions": "stylingSuggestions",
            "seasonal_relevance": "seasonalRelevance",
            "durability_longevity": "durabilityInfo",
        }
        return mapping.get(gap_type)

    def _validate_jsonld(self, schema: dict) -> bool:
        """Basic JSON-LD validation."""
        if not isinstance(schema, dict):
            return False
        if schema.get("@context") != "https://schema.org":
            return False
        if schema.get("@type") != "Product":
            return False
        if not schema.get("name"):
            return False
        try:
            json.dumps(schema)
            return True
        except (TypeError, ValueError):
            return False
