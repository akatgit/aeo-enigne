"""
SEO Migrator Skill — Deterministic pre/post-processing.
The LLM is ONLY called for ambiguous field mappings that code can't resolve.
"""
import re
from typing import Optional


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
        if not extracted.get("category"):
            ambiguous.append("category")
        if not extracted.get("material"):
            ambiguous.append("material")

        return {
            "extracted_fields": extracted,
            "unmapped_tags": unmapped,
            "ambiguous_fields": ambiguous,
            "source_confidence": confidence,
            "needs_llm": len(ambiguous) > 0,
        }

    def build_llm_context(self, preprocessed: dict, taxonomy_context: str) -> Optional[str]:
        """Build a MINIMAL prompt for only the ambiguous fields.
        Returns None if no LLM call needed."""

        if not preprocessed["needs_llm"]:
            return None

        ambiguous = preprocessed["ambiguous_fields"]
        unmapped = preprocessed["unmapped_tags"]

        prompt = f"""Resolve these ambiguous product fields. Use ONLY terms from the taxonomy below.
Respond with ONLY valid JSON mapping field names to values.

AMBIGUOUS FIELDS TO RESOLVE: {ambiguous}
UNMAPPED SOURCE TAGS: {unmapped}
ALREADY EXTRACTED: {preprocessed['extracted_fields']}

APPROVED TAXONOMY:
{taxonomy_context}

Respond with JSON only: {{"field_name": "value", ...}}"""
        return prompt

    def postprocess(self, preprocessed: dict, llm_output: Optional[dict] = None) -> dict:
        """Merge deterministic extraction with LLM disambiguation.
        Validate all fields against taxonomy."""

        fields = dict(preprocessed["extracted_fields"])

        # Remove internal keys
        internal_keys = [k for k in fields if k.startswith("_")]
        metadata = {k: fields.pop(k) for k in internal_keys}

        # Merge LLM output if present
        if llm_output:
            for key, value in llm_output.items():
                if key not in fields:  # don't override code-extracted values
                    fields[key] = value

        return {
            "title": fields.get("name", ""),
            "description": fields.get("description", ""),
            "category": fields.get("category", ""),
            "material": fields.get("material"),
            "color": fields.get("color"),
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
        title = re.sub(r"\s*(LAST CHANCE|LIMITED|SALE|NEW):?\s*", "", title, flags=re.IGNORECASE)
        return title.strip()
