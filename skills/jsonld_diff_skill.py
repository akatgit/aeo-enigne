"""
JSON-LD Diff Skill — deterministic structural diff + LLM explanation.

This is a comparison feature on top of a COMPLETED run, not a pipeline step:
it reads the existing JSON-LD captured at "Scrape URL" ingestion time (see
skills/scrape_url_skill.py's existing_jsonld extraction, and
Product.existing_jsonld's docstring in db/models.py) and a run's own
generated_schema.jsonld, and shows the merchandiser what changed between
them. It does not touch extraction, the pipeline, or any of the 5 existing
skills — only products ingested via URL scraping have an existing_jsonld to
compare against at all (api/main.py's endpoint gates on that before this
skill is ever invoked).

The structural diff (preprocess) is 100% code — same two JSON-LD documents
in, same diff out, every time, matching every other skill's "code decides
what's true, the LLM only writes prose" split (see e.g. seo_migrator_skill.py's
module docstring). The LLM's only job (build_llm_context/postprocess) is a
short, plain-language gloss on what the diff means for AI search
discoverability — grounded strictly in the diff's own added/improved/
unchanged property lists, nothing else, so it can't invent a claim the
structural comparison doesn't support.
"""
import json
from typing import Optional

# @context/@type are structural JSON-LD plumbing, not product-describing
# properties, so they're excluded from the comparison entirely.
_STRUCTURAL_KEYS = {"@context", "@type", "additionalProperty"}


def _flatten_properties(jsonld: dict) -> dict:
    """{property_name: value} for every product-describing property in a
    JSON-LD document. additionalProperty entries are expanded into their
    own named properties (keyed by their own "name" field) rather than left
    as one opaque list — a named property like "occasionContext" is the
    actual unit a merchandiser compares, not the wrapper array it happens to
    be stored in."""
    flat = {}
    for key, value in (jsonld or {}).items():
        if key in _STRUCTURAL_KEYS:
            continue
        if value not in (None, "", [], {}):
            flat[key] = value

    for prop in (jsonld or {}).get("additionalProperty") or []:
        if isinstance(prop, dict) and prop.get("name"):
            flat[prop["name"]] = prop.get("value")

    return flat


def _normalize(value) -> str:
    """A stable, order-independent string form for equality comparison.
    Two schemas built by different systems can list the same array values in
    a different order (e.g. occasionContext: ["travel", "commuting"] vs.
    ["commuting", "travel"]) — that's not a real content change, just
    incidental ordering, so it shouldn't count as "improved"."""
    if isinstance(value, list):
        return json.dumps(sorted(json.dumps(v, sort_keys=True) for v in value))
    return json.dumps(value, sort_keys=True)


class JsonLdDiffSkill:
    """preprocess() does the entire structural comparison — deterministic,
    reproducible, no LLM involved. build_llm_context()/postprocess() add
    only a short plain-language gloss on top of that comparison, never a
    second opinion on what changed."""

    def preprocess(self, existing_jsonld: Optional[dict], generated_jsonld: Optional[dict]) -> dict:
        """Gate on whether there's an existing JSON-LD to compare against at
        all — no existing_jsonld means nothing to diff, not malformed input."""
        if not existing_jsonld:
            return {"needs_llm": False}

        existing_flat = _flatten_properties(existing_jsonld)
        generated_flat = _flatten_properties(generated_jsonld or {})

        added = sorted(k for k in generated_flat if k not in existing_flat)
        common = set(existing_flat) & set(generated_flat)
        improved = sorted(k for k in common if _normalize(existing_flat[k]) != _normalize(generated_flat[k]))
        unchanged = sorted(k for k in common if _normalize(existing_flat[k]) == _normalize(generated_flat[k]))
        not_carried_over = sorted(k for k in existing_flat if k not in generated_flat)

        return {
            "existing_property_count": len(existing_flat),
            "generated_property_count": len(generated_flat),
            "added_properties": added,
            "improved_properties": improved,
            "unchanged_properties": unchanged,
            "not_carried_over_properties": not_carried_over,
            "needs_llm": True,
        }

    def build_llm_context(self, preprocessed: dict) -> Optional[str]:
        if not preprocessed["needs_llm"]:
            return None

        prompt = f"""A product's existing on-page JSON-LD had {preprocessed['existing_property_count']} \
structured properties; this engine's generated JSON-LD has {preprocessed['generated_property_count']}.

Added properties (new, weren't in the existing schema): {preprocessed['added_properties'] or 'none'}
Improved properties (present in both, content changed): {preprocessed['improved_properties'] or 'none'}
Unchanged properties (present in both, identical content): {preprocessed['unchanged_properties'] or 'none'}

Write 1-2 sentences, plain language, explaining what this means for how AI search
engines (ChatGPT, Perplexity, Google AI) can discover and recommend this product.
Ground every claim strictly in the property lists above — reference only THAT a
property was added/improved/unchanged, never invent details about what any
specific property's value actually says. Do not mention any property name that
isn't listed above.

Respond with ONLY the explanation text (no JSON, no quotes)."""
        return prompt

    def postprocess(self, preprocessed: dict, llm_output: Optional[str] = None) -> dict:
        """Combines the deterministic diff with the LLM's explanation (or a
        code-generated fallback sentence, built from the same counts already
        computed, if the LLM is unavailable — same safety-net philosophy as
        schema_synthesis_skill.py's own description fallback)."""
        if not preprocessed["needs_llm"]:
            return {"has_comparison": False}

        explanation = (llm_output or "").strip().strip('"').strip("'")
        if not explanation:
            explanation = (
                f"The generated schema adds {len(preprocessed['added_properties'])} new and improves "
                f"{len(preprocessed['improved_properties'])} existing properties, giving AI search "
                f"engines more structured detail to work with."
            )

        return {
            "has_comparison": True,
            "existing_property_count": preprocessed["existing_property_count"],
            "generated_property_count": preprocessed["generated_property_count"],
            "added_properties": preprocessed["added_properties"],
            "improved_properties": preprocessed["improved_properties"],
            "unchanged_properties": preprocessed["unchanged_properties"],
            "not_carried_over_properties": preprocessed["not_carried_over_properties"],
            "explanation": explanation,
        }
