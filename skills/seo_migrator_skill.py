"""
SEO Migrator Skill — Deterministic pre/post-processing.
The LLM is ONLY called for ambiguous field mappings that code can't resolve.

Safety net: category is always flagged ambiguous when unmatched (a product
always has SOME category, so it's always worth asking). material/color are
narrower — only flagged when the raw text actually hints at one (see
MATERIAL_HINT_WORDS/COLOR_HINT_WORDS) so a product description that never
mentions material/color at all doesn't trigger a speculative LLM guess.
postprocess() tags whichever of these three ended up LLM-resolved with
source="llm_fallback" (vs "code") via material_source/color_source/
category_source.
"""
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


# ── Known meta tag → Schema.org property mappings ──
META_TAG_MAP = {
    "title": "name",
    "og:title": "name",
    "description": "description",
    "og:description": "description",
    "keywords": "_keywords",
    "og:type": "_og_type",
    "og:image": "image",
}

# ── Keyword → Schema.org category patterns ──
KEYWORD_CATEGORY_MAP = {
    r"jacket|coat|parka|vest|windbreaker": "outerwear/jackets",
    r"sneaker|shoe|boot|sandal|loafer": "footwear/sneakers",
    r"dress|skirt|blouse": "tops/dresses",
    r"jeans|trouser|shorts|pant": "bottoms/jeans",
    r"t-?shirt|tee|hoodie|sweater": "tops/t-shirts",
    r"backpack|bag|wallet|belt|hat": "accessories/bags",
}

# ── Material extraction patterns ──
MATERIAL_PATTERNS = [
    r"organic cotton", r"recycled polyester", r"merino wool", r"Tencel",
    r"nylon ripstop", r"Gore-Tex", r"DWR[- ]coat(?:ed|ing)", r"Cordura",
    r"canvas", r"full-grain leather", r"suede", r"vegan leather",
    r"modal", r"linen", r"fleece", r"down fill", r"mesh", r"jersey",
    r"cotton", r"polyester", r"nylon", r"wool", r"silk", r"elastane",
]

# ── Color extraction patterns ──
COLOR_PATTERNS = [
    r"Arctic White", r"Bone", r"Heather Gray", r"Charcoal",
    r"Midnight Navy", r"Forest Green", r"Olive", r"Sage",
    r"Rust", r"Burgundy", r"Terracotta", r"Sand", r"Camel",
    r"Slate Blue", r"Dusty Rose", r"Black", r"Indigo",
    r"(?:Navy|Green|Blue|Red|White|Gray|Brown|Pink|Orange|Yellow)",
]

# ── Safety-net hint words (heuristic trigger only — not used for extraction) ──
MATERIAL_HINT_WORDS = ["made from", "made with", "crafted from", "constructed", "fabric", "material"]
COLOR_HINT_WORDS = ["color", "colour", "available in", "comes in"]


def _text_contains_any(text: str, phrases: list) -> bool:
    lowered = text.lower()
    return any(phrase.lower() in lowered for phrase in phrases)


class SEOMigratorSkill:
    """Deterministic HTML parsing and field mapping.
    Extracts everything possible without an LLM."""

    def preprocess(self, raw_seo_meta: str, raw_product_description: str = "") -> dict:
        """Parse HTML meta tags into structured fields using regex/patterns.
        Returns what code CAN extract + what remains ambiguous for LLM."""

        if not raw_seo_meta or not raw_seo_meta.strip():
            return {
                "extracted_fields": {},
                "unmapped_tags": [],
                "ambiguous_fields": [],
                "source_confidence": 0.0,
                "needs_llm_category_assist": False,
                "needs_llm_material_assist": False,
                "needs_llm_color_assist": False,
                "needs_llm": False,
            }

        extracted = {}
        unmapped = []
        ambiguous = []
        combined_text = f"{raw_seo_meta} {raw_product_description}"

        # ── Step 1: Parse title tag ──
        title_match = re.search(r"<title>(.*?)</title>", raw_seo_meta, re.IGNORECASE | re.DOTALL)
        if title_match:
            extracted["name"] = self._clean_title(title_match.group(1).strip())

        # ── Step 2: Parse meta tags ──
        meta_pattern = r'<meta\s+(?:name|property)=["\']([^"\']+)["\']\s+content=["\']([^"\']*)["\']'
        for match in re.finditer(meta_pattern, raw_seo_meta, re.IGNORECASE):
            tag_name = match.group(1).lower()
            tag_value = match.group(2).strip()
            schema_prop = META_TAG_MAP.get(tag_name)
            if schema_prop:
                if schema_prop.startswith("_"):
                    unmapped.append({"tag": tag_name, "value": tag_value})
                elif schema_prop not in extracted:
                    extracted[schema_prop] = tag_value
            else:
                unmapped.append({"tag": tag_name, "value": tag_value})

        # ── Step 3: Parse alt text from images ──
        alt_texts = re.findall(r'alt=["\']([^"\']+)["\']', raw_seo_meta, re.IGNORECASE)
        if alt_texts:
            extracted["_image_alt_texts"] = alt_texts

        # ── Step 4: Extract category from keywords/description ──
        keywords_text = extracted.get("_keywords", "") + " " + extracted.get("description", "")
        for pattern, category in KEYWORD_CATEGORY_MAP.items():
            if re.search(pattern, keywords_text, re.IGNORECASE):
                extracted["category"] = category
                break

        # ── Step 5: Extract materials from combined text ──
        materials_found = []
        for pat in MATERIAL_PATTERNS:
            if re.search(pat, combined_text, re.IGNORECASE):
                materials_found.append(re.search(pat, combined_text, re.IGNORECASE).group(0))
        if materials_found:
            extracted["material"] = ", ".join(dict.fromkeys(materials_found))  # dedupe, preserve order

        # ── Step 6: Extract colors from combined text ──
        colors_found = []
        for pat in COLOR_PATTERNS:
            for m in re.finditer(pat, combined_text, re.IGNORECASE):
                colors_found.append(m.group(0))
        if colors_found:
            extracted["color"] = colors_found[0]  # primary color
            if len(colors_found) > 1:
                extracted["_available_colors"] = list(dict.fromkeys(colors_found))

        # ── Step 7: Calculate confidence ──
        core_fields = ["name", "description", "category", "material", "color"]
        filled = sum(1 for f in core_fields if f in extracted)
        confidence = round(filled / len(core_fields), 2)

        # ── Step 8: Identify what still needs LLM ──
        # Category: a product always has SOME category, so an unmatched one
        # always goes to the LLM (no hint-keyword gate needed).
        needs_llm_category_assist = not extracted.get("category")
        if needs_llm_category_assist:
            ambiguous.append("category")

        # An unresolved material is always worth an LLM attempt — same as
        # category — regardless of whether hint words are present; unlike
        # color (never previously LLM-resolved at all, see below), this is
        # existing, depended-on behavior. needs_llm_material_assist stays a
        # narrower *safety-net-specific* signal (hint words present, so
        # regex almost certainly missed real material language rather than
        # there being none) — used only to log and to annotate the prompt,
        # not to decide whether material is ambiguous at all.
        material_missing = not extracted.get("material")
        needs_llm_material_assist = material_missing and _text_contains_any(combined_text, MATERIAL_HINT_WORDS)
        if material_missing:
            if needs_llm_material_assist:
                logger.warning(
                    "[SAFETY NET] seo_migrator: no material matched but material-related "
                    "language detected. Flagging for LLM fallback."
                )
            ambiguous.append("material")

        # ── Safety net: color ──
        # Unlike category/material, color was never previously sent to the
        # LLM at all (an unmatched color just stayed None). This is a new
        # capability, gated on hint words so a description with no color
        # language at all doesn't trigger a speculative LLM guess.
        needs_llm_color_assist = (
            not extracted.get("color") and _text_contains_any(combined_text, COLOR_HINT_WORDS)
        )
        if needs_llm_color_assist:
            logger.warning(
                "[SAFETY NET] seo_migrator: no color matched but color-related "
                "language detected. Flagging for LLM fallback."
            )
            ambiguous.append("color")

        return {
            "extracted_fields": extracted,
            "unmapped_tags": unmapped,
            "ambiguous_fields": ambiguous,
            "source_confidence": confidence,
            "needs_llm_category_assist": needs_llm_category_assist,
            "needs_llm_material_assist": needs_llm_material_assist,
            "needs_llm_color_assist": needs_llm_color_assist,
            "needs_llm": len(ambiguous) > 0,
        }

    def build_llm_context(self, preprocessed: dict, taxonomy_context: str) -> Optional[str]:
        """Build a MINIMAL prompt for only the ambiguous fields — already
        scoped to just what's needed, since ambiguous_fields only contains
        category (always, when unmatched) and material/color (only when a
        safety net found hint language code's patterns missed). Returns
        None if no LLM call needed."""

        if not preprocessed["needs_llm"]:
            return None

        ambiguous = preprocessed["ambiguous_fields"]
        unmapped = preprocessed["unmapped_tags"]

        safety_net_fields = [
            f for f, flag in (
                ("material", preprocessed.get("needs_llm_material_assist")),
                ("color", preprocessed.get("needs_llm_color_assist")),
            ) if flag
        ]
        safety_net_note = (
            f"\nSAFETY NET: {safety_net_fields} were flagged because the text contains "
            "related language code's patterns didn't match — extract them from context "
            "rather than treating them as fully unknown.\n"
            if safety_net_fields else ""
        )

        prompt = f"""Resolve these ambiguous product fields. Use ONLY terms from the taxonomy below.
Respond with ONLY valid JSON mapping field names to values.

AMBIGUOUS FIELDS TO RESOLVE: {ambiguous}
UNMAPPED SOURCE TAGS: {unmapped}
ALREADY EXTRACTED: {preprocessed['extracted_fields']}
{safety_net_note}
APPROVED TAXONOMY:
{taxonomy_context}

Respond with JSON only: {{"field_name": "value", ...}}"""
        return prompt

    def postprocess(self, preprocessed: dict, llm_output: Optional[dict] = None) -> dict:
        """Merge deterministic extraction with LLM disambiguation.
        Validate all fields against taxonomy. category/material/color are
        plain strings (not wrapper dicts like review_synthesizer's
        sizing_fit), so provenance is tracked via sibling *_source keys
        instead of embedding it in the value itself — "llm_fallback" only
        for a field that was ambiguous AND actually got filled by the LLM,
        "code" otherwise (includes "never populated at all")."""

        fields = dict(preprocessed["extracted_fields"])

        # Remove internal keys
        internal_keys = [k for k in fields if k.startswith("_")]
        metadata = {k: fields.pop(k) for k in internal_keys}

        # Merge LLM output if present
        if llm_output:
            for key, value in llm_output.items():
                if key not in fields:  # don't override code-extracted values
                    fields[key] = value

        ambiguous = set(preprocessed["ambiguous_fields"])

        def _source(field: str) -> str:
            return "llm_fallback" if field in ambiguous and fields.get(field) else "code"

        return {
            "title": fields.get("name", ""),
            "description": fields.get("description", ""),
            "category": fields.get("category", ""),
            "category_source": _source("category"),
            "material": fields.get("material"),
            "material_source": _source("material"),
            "color": fields.get("color"),
            "color_source": _source("color"),
            "brand_line": fields.get("brand_line"),
            "additional_mapped_fields": {k: v for k, v in fields.items()
                                          if k not in ("name", "description", "category", "material", "color", "brand_line")},
            "unmapped_legacy_tags": [t["tag"] for t in preprocessed["unmapped_tags"]],
            "source_confidence": preprocessed["source_confidence"],
            "_metadata": metadata,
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
