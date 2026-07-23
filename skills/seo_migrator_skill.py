"""
SEO Migrator Skill — LLM-first extraction.

Legacy SEO meta HTML is too inconsistent (duplicate tags, non-standard
attributes, malformed markup, template placeholders) for regex to extract
reliably — every pattern added to cover one merchant's markup broke on the
next one's. Code's job here is narrower than in the other skills: decide
whether there's anything to extract at all (preprocess), then validate
whatever the LLM returns against the approved taxonomy (postprocess) so an
invalid or hallucinated category/material/color never reaches the schema.
Title cleanup (_clean_title) still runs in code — stripping brand suffixes
and promotional words is a pure string operation, not an extraction
decision.
"""
import json
import logging
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

TAXONOMY_PATH = Path(__file__).resolve().parent.parent / "data" / "brand_taxonomy.json"

_CORE_FIELDS = ("name", "description", "category", "material", "color")


def _load_taxonomy() -> dict:
    return json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))


def _valid_categories(taxonomy: dict) -> dict:
    """{"outerwear/jackets" lowercased: canonical-cased} across every
    parent/subcategory pair in the taxonomy."""
    valid = {}
    for parent, info in taxonomy.get("categories", {}).items():
        for sub in info.get("subcategories", []):
            combined = f"{parent}/{sub}"
            valid[combined.lower()] = combined
    return valid


def _valid_terms(terms: list) -> dict:
    return {t.lower(): t for t in terms if isinstance(t, str)}


def _validate(value, valid_terms: dict) -> Optional[str]:
    """value if it (case-insensitively) matches an approved taxonomy term,
    else None — never passes an unapproved or hallucinated term through."""
    if not isinstance(value, str) or not value.strip():
        return None
    return valid_terms.get(value.strip().lower())


def _validate_material(value, valid_terms: dict) -> Optional[str]:
    """Like _validate(), but material is allowed to be a comma-separated
    list of approved terms (a product legitimately combining a shell fabric
    and a coating, e.g. "recycled polyester, DWR-coated") — each part is
    validated independently and only the approved ones survive, rather than
    requiring the whole string to match a single taxonomy entry."""
    if not isinstance(value, str) or not value.strip():
        return None
    matched = [valid_terms[p] for p in (part.strip().lower() for part in value.split(",")) if p in valid_terms]
    return ", ".join(dict.fromkeys(matched)) or None


class SEOMigratorSkill:
    """preprocess() decides whether there's SEO meta worth sending to the
    LLM at all. The LLM does the actual field extraction — malformed HTML,
    duplicate tags, and ambiguous category/material/color calls are exactly
    the kind of judgment regex can't make reliably. postprocess() is the
    enforcement layer: every taxonomy-governed field gets validated against
    data/brand_taxonomy.json before it's allowed into migrated_fields."""

    def preprocess(self, raw_seo_meta: str, raw_product_description: str = "") -> dict:
        """No parsing here — just gate on whether there's anything to send
        the LLM. Empty raw_seo_meta means an empty product listing, not
        malformed input, so it's handled without a wasted LLM call."""
        if not raw_seo_meta or not raw_seo_meta.strip():
            return {"raw_html": "", "raw_description": raw_product_description or "", "needs_llm": False}

        return {
            "raw_html": raw_seo_meta,
            "raw_description": raw_product_description or "",
            "needs_llm": True,
        }

    def build_llm_context(self, preprocessed: dict, taxonomy_context: str) -> Optional[str]:
        """One extraction prompt — no code-extracted fields to avoid
        re-deriving, unlike the other skills' prompts, since code no longer
        extracts anything upstream of this call."""
        if not preprocessed["needs_llm"]:
            return None

        prompt = f"""Extract product fields from this HTML. It may be malformed, have
duplicate tags, or non-standard attributes — handle it gracefully rather than
failing. Pick the BEST value if duplicates exist (e.g. two <title> tags, or a
<meta name="description"> that disagrees with an og:description). Skip
template placeholders (e.g. "{{PRODUCT_NAME}}", "Lorem ipsum", "TODO", "TBD")
rather than extracting them as real values. Use ONLY taxonomy terms for
category/material/color — if nothing in the taxonomy genuinely fits, omit
that field rather than inventing or approximating one. category MUST be
"parent/subcategory" (e.g. "outerwear/jackets", "footwear/sneakers") joining
one of the taxonomy's category names with one of ITS OWN subcategories —
never the subcategory alone. material may be a comma-separated list of
approved terms if the product genuinely combines more than one (e.g. a shell
fabric plus a coating) — each term must still come from the taxonomy.

RAW HTML:
{preprocessed['raw_html']}

PRODUCT DESCRIPTION (additional context, may be empty):
{preprocessed['raw_description']}

APPROVED TAXONOMY:
{taxonomy_context}

Respond with ONLY valid JSON:
{{"name": "string", "description": "string", "category": "string", "material": "string", "color": "string", "confidence": 0.0}}"""
        return prompt

    def postprocess(self, preprocessed: dict, llm_output: Optional[dict] = None) -> dict:
        """Validate every taxonomy-governed field against
        data/brand_taxonomy.json — an unapproved or hallucinated
        category/material/color is dropped (None/"") rather than passed
        through. source_confidence is the fraction of the 5 core fields
        (name, description, category, material, color) that survived with a
        real, valid value — same meaning as before, just computed from what
        the LLM filled instead of what regex matched."""
        llm_output = llm_output if isinstance(llm_output, dict) else {}

        taxonomy = _load_taxonomy()
        valid_categories = _valid_categories(taxonomy)
        valid_materials = _valid_terms(taxonomy.get("materials", {}).get("approved_terms", []))
        valid_colors = _valid_terms(taxonomy.get("color_palette", {}).get("approved_color_names", []))

        raw_name = llm_output.get("name")
        name = self._clean_title(raw_name) if isinstance(raw_name, str) and raw_name.strip() else ""

        raw_description = llm_output.get("description")
        description = raw_description.strip() if isinstance(raw_description, str) else ""

        category = _validate(llm_output.get("category"), valid_categories)
        if llm_output.get("category") and not category:
            logger.warning(
                "seo_migrator: LLM category %r isn't in the approved taxonomy; dropping it.",
                llm_output.get("category"),
            )

        material = _validate_material(llm_output.get("material"), valid_materials)
        if llm_output.get("material") and not material:
            logger.warning(
                "seo_migrator: LLM material %r isn't in the approved taxonomy; dropping it.",
                llm_output.get("material"),
            )

        color = _validate(llm_output.get("color"), valid_colors)
        if llm_output.get("color") and not color:
            logger.warning(
                "seo_migrator: LLM color %r isn't in the approved taxonomy; dropping it.",
                llm_output.get("color"),
            )

        filled = sum(1 for v in (name, description, category, material, color) if v)
        confidence = round(filled / len(_CORE_FIELDS), 2)

        return {
            "title": name,
            "description": description,
            "category": category or "",
            "category_source": "llm" if category else "unresolved",
            "material": material,
            "material_source": "llm" if material else "unresolved",
            "color": color,
            "color_source": "llm" if color else "unresolved",
            "brand_line": None,
            "source_confidence": confidence,
        }

    def _clean_title(self, raw_title: str) -> str:
        """Remove brand suffixes, pipe separators, promotional text."""
        title = re.sub(r"\s*[\|–—-]\s*(TrailCo|Shop|Buy|Official).*$", "", raw_title, flags=re.IGNORECASE)
        # \b...\b (not \s*...\s*) so removing a mid-title word like "Limited"
        # doesn't eat both surrounding spaces and mash its neighbors together
        # (e.g. "TrailCo Limited Edition" -> "TrailCoEdition"). Collapse the
        # resulting run of whitespace afterward instead.
        title = re.sub(r"\b(LAST CHANCE|LIMITED|SALE|NEW)\b:?", "", title, flags=re.IGNORECASE)
        title = re.sub(r"\s+", " ", title)
        return title.strip()
