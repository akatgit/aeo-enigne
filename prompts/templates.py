"""
AEO Content Enrichment Engine — LLM Prompt Templates (Minimal)

These prompts are INTENTIONALLY short. The skill layer (skills/) handles
all parsing, counting, mapping, and validation. The LLM is only called for
tasks that genuinely need language understanding.

Each prompt receives PRE-CALCULATED data from the skill's preprocess() method.
The LLM must NOT override code-extracted metrics.
"""

# ═══════════════════════════════════════════════════════
# SEO MIGRATOR — LLM resolves ambiguous field mappings only
# Called only when skill.preprocess() sets needs_llm=True
# ═══════════════════════════════════════════════════════

SEO_MIGRATOR_LLM = """Resolve these ambiguous product fields. Use ONLY terms from the taxonomy.
Respond with ONLY valid JSON mapping field names to values.

AMBIGUOUS FIELDS: {ambiguous_fields}
UNMAPPED TAGS: {unmapped_tags}
ALREADY EXTRACTED BY CODE: {extracted_fields}

APPROVED TAXONOMY:
{taxonomy_context}

PAST CORRECTIONS:
{memory_context}

JSON only: {{"field_name": "value"}}"""


# ═══════════════════════════════════════════════════════
# REVIEW SYNTHESIZER — LLM writes prose from pre-calculated metrics
# Metrics are calculated by code and are AUTHORITATIVE
# ═══════════════════════════════════════════════════════

REVIEW_SYNTHESIZER_LLM = """You are refining review insights. Metrics below were extracted BY CODE — do NOT recalculate.

PRE-CALCULATED (authoritative, do not override):
- Reviews: {total_count} | Rating: {avg_rating}
- Sizing: {sizing_direction} ({sizing_magnitude}) | Confidence: {sizing_confidence}
- Sentiment: +{positive}% / neutral {neutral}% / -{negative}%
- Contexts: {wear_contexts} | Weather: {weather_mentions}

YOUR 3 TASKS (nothing else):
1. Write 1-sentence sizing guidance text
2. Estimate comfort score (1-5) from review language
3. Count durability mentions, summarize in 1 sentence

BRAND TERMS: {taxonomy_context}
PAST CORRECTIONS: {memory_context}
REVIEW EXCERPTS: {review_excerpts}

JSON only:
{{"sizing_guidance_text": "", "comfort_score": 0, "durability_mentions": 0, "durability_summary": "", "flagged_claims": []}}"""


# ═══════════════════════════════════════════════════════
# MULTI-MODAL TAGGER — LLM confirms/rejects tag candidates + assigns confidence
# Candidate list is pre-built by skill from approved vocabulary
# ═══════════════════════════════════════════════════════

MULTIMODAL_TAGGER_LLM = """Match the design copy below against the approved tag vocabulary.

CANDIDATE TAGS (pre-identified by code): {candidate_tags}

DESIGN COPY:
{design_copy}

PRODUCT CONTEXT: {product_description}

APPROVED VOCABULARY:
{taxonomy_context}

PAST CORRECTIONS: {memory_context}

TASKS:
1. Confirm or reject each candidate tag
2. Add any MISSED tags (must be from approved vocabulary only)
3. Assign confidence (0.0-1.0) and category to each

JSON only:
[{{"label": "", "category": "silhouette|era|color_palette|texture|occasion|aesthetic_movement|fit_style", "confidence": 0.0, "source_phrase": ""}}]"""


# ═══════════════════════════════════════════════════════
# GAP FINDER — LLM generates fill suggestions for code-identified gaps
# Gap identification is done by code. LLM does NOT decide what is a gap.
# ═══════════════════════════════════════════════════════

GAP_FINDER_LLM = """Write brief fill suggestions for these gaps (identified by code — do not question them).

GAPS TO FILL:
{gap_list}

PRODUCT DESCRIPTION: {product_description}
BRAND TERMS: {taxonomy_context}
PAST CORRECTIONS: {memory_context}

RULES: 1-2 sentences each. Only facts from product description. Null if no data available.

JSON only: [{{"gap_type": "", "suggested_fill": ""}}]"""


# ═══════════════════════════════════════════════════════
# SCHEMA SYNTHESIS — LLM writes ONLY the description field
# The JSON-LD structure is assembled by code
# ═══════════════════════════════════════════════════════

SCHEMA_SYNTHESIS_LLM = """Write a 2-3 sentence product description for this schema.

PRODUCT: {product_name} | CATEGORY: {category} | MATERIAL: {material}
CUSTOMER PRAISE: {praise_themes}
WEAR CONTEXTS: {wear_contexts}
STYLE: {style_tags}

SIMILAR APPROVED DESCRIPTIONS: {schema_examples}
BRAND VOICE: {taxonomy_context}
PAST CORRECTIONS: {memory_context}

Rules: Concise. Factual. Brand vocabulary only. No superlatives, health claims, or competitors.

Respond with ONLY the description text (no JSON, no quotes)."""


# ═══════════════════════════════════════════════════════
# GUARDRAIL: LLM JUDGE — catches subjective issues code can't
# Deterministic checks (PII, denylist, legal terms) already ran
# ═══════════════════════════════════════════════════════

LLM_JUDGE = """Review this JSON-LD for issues code checks missed.
Deterministic checks ALREADY caught: PII, profanity, legal terms, competitors.

YOU check ONLY:
1. Tone — matches brand voice?
2. Hallucination — every claim traceable to source data?
3. Negative framing — technically accurate but positions product badly?
4. Coherence — any contradictions within the schema?

SCHEMA: {schema}
SOURCE SUMMARY: {source_summary}
BRAND VOICE: {taxonomy_context}

JSON only:
{{"status": "passed|failed", "violations": [{{"check_type": "", "field_path": "", "description": "", "severity": "critical|moderate", "suggested_fix": ""}}]}}"""


# ═══════════════════════════════════════════════════════
# SELF-CORRECT — LLM fixes only what code couldn't fix
# Code already stripped PII, profanity, competitor names, superlative patterns
# ═══════════════════════════════════════════════════════

SELF_CORRECT_LLM = """Fix these remaining violations. Code already removed PII, profanity, competitor names, and obvious superlatives.

REMAINING VIOLATIONS (code couldn't fix these):
{remaining_violations}

ORIGINAL SCHEMA:
{schema}

Fix ONLY the flagged issues. Minimal edits. Return the complete corrected JSON-LD as valid JSON."""


# ═══════════════════════════════════════════════════════
# CONTROL ROOM — on-demand, single-field AI fix suggestion
# Human-triggered (the override editor's "Fix with AI" button, never
# auto-applied — the merchandiser reviews/edits the suggestion before it's
# saved through the normal POST /api/approve flow, same as a manual fix.
# ═══════════════════════════════════════════════════════

SUGGEST_FIELD_FIX = """A guardrail flagged one field in a product's JSON-LD schema during merchandiser review. Propose a corrected replacement for ONLY that field's text.

FIELD: {field_path}
CURRENT (FLAGGED) TEXT: {flagged_text}

VIOLATION: {check_type} — {violation_description}

GUARDRAIL GUIDANCE (legal/compliance rules that may apply):
{guardrail_guidance}

BRAND VOICE:
{brand_voice}

SOURCE DATA (for factual grounding — do not introduce claims beyond this):
{source_summary}

PAST MERCHANDISER CORRECTIONS FOR THIS CATEGORY: {memory_context}

Rules: Fix ONLY the flagged issue. Keep the field's meaning and length similar. Stay factual — do not introduce claims beyond the source data. Match brand voice. Respond with ONLY the corrected text for this field — no JSON, no quotes, no explanation."""
