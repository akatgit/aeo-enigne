"""
Multi-Modal Tagger Skill — deterministic vocabulary loading and output
validation. The LLM does the actual tagging: it reads the full design copy
itself and picks whatever approved terms genuinely apply, including ones
implied by paraphrased language (e.g. design copy saying "technical
minimalism" implies the approved term "minimalist") — an exact-match regex
pre-scan couldn't do better than that anyway, so preprocess() doesn't
attempt one. Code never assigns confidence scores itself and never lets an
unapproved label through — that's what postprocess() enforces.
"""
import json
from typing import Optional

from config.paths import TAXONOMY_PATH

CONFIDENCE_THRESHOLD = 0.4

# Where each category's approved terms live in brand_taxonomy.json.
# postprocess() only reads the term keys (the approved-label set) — the
# per-source category values aren't used for validation, since the LLM
# assigns its own category from the full enum (silhouette|era|color_palette|
# texture|occasion|aesthetic_movement|fit_style) for every tag it returns.
_VOCABULARY_SOURCES = (
    (("style_descriptors", "approved"), "aesthetic_movement"),
    (("occasion_contexts",), "occasion"),
    (("color_palette", "approved_color_names"), "color_palette"),
    (("fit_terminology", "fit_descriptors"), "fit_style"),
)


def _dig(data: dict, path: tuple):
    for key in path:
        data = data.get(key, {}) if isinstance(data, dict) else {}
    return data


def _load_vocabulary() -> dict:
    """{approved term: default category}, built fresh from brand_taxonomy.json
    each call so edits to the taxonomy are picked up without a restart."""
    taxonomy = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    vocabulary = {}
    for path, category in _VOCABULARY_SOURCES:
        terms = _dig(taxonomy, path)
        if not isinstance(terms, list):
            continue
        for term in terms:
            vocabulary.setdefault(term, category)
    return vocabulary


class MultiModalTaggerSkill:
    """Deterministic vocabulary loading + output validation. Tag discovery
    and confidence scoring are entirely the LLM's job — see the class
    docstring above."""

    def preprocess(self, raw_design_copy: Optional[str], raw_product_description: str = "") -> dict:
        """No parsing here — just gate on whether there's design copy worth
        sending to the LLM at all. There's no code-computed candidate list
        to build: the LLM already scans the full copy clause by clause (see
        build_llm_context()'s tasks), so a regex pre-match would only ever
        find a subset of what the LLM finds on its own.

        When there's no design copy at all, falls back to the product
        description rather than skipping tagging entirely: design copy is
        manual-only and often just isn't filled in (e.g. every product
        ingested via the "Scrape URL" tab has none — see
        skills/scrape_url_skill.py), but a real product description
        ("tailored fit... classic silhouette...") still carries genuine
        style/fit signal, just written for a different purpose than a
        design/lookbook brief. "source" records which one is actually being
        analyzed, for postprocess() to stamp onto its output. The
        "design_copy" key always holds whichever text that is (design copy,
        or the description when that's the fallback) — graph/nodes.py's
        multimodal_tagger_node reads preprocessed["design_copy"]
        unconditionally for its RAG/memory queries, so this key must stay
        populated either way rather than adding a differently-named key
        just for the fallback text."""
        design_copy = raw_design_copy or ""
        product_description = raw_product_description or ""

        if design_copy.strip():
            return {
                "design_copy": design_copy,
                "product_description": product_description,
                "source": "design_copy",
                "needs_llm": True,
            }

        if product_description.strip():
            return {
                "design_copy": product_description,
                "product_description": product_description,
                "source": "inferred_from_description",
                "needs_llm": True,
            }

        return {"needs_llm": False}

    def build_llm_context(
        self, preprocessed: dict, taxonomy_context: str, memory_context: str,
        feedback: Optional[str] = None,
    ) -> Optional[str]:
        """Minimal prompt: the raw text + the approved vocabulary constraint.
        The LLM does the actual tagging — finding what applies and assigning
        confidence + category to everything. Branches on preprocessed["source"]
        (see preprocess()): real design copy is direct, deliberately-written
        style language, so the prompt asks the LLM to mine it fully; a
        product description is written for a different purpose and only
        carries INCIDENTAL style signal, so that branch asks for restraint
        instead — same conservatism guardrail every other skill's LLM-inferred
        content gets (e.g. seo_migrator dropping an unapproved category rather
        than guessing one).

        feedback is set only on a POST /api/rerun/{run_id} call (a
        merchandiser rejected the previous run and typed a reason) — see
        graph/pipeline.py's AEOState docstring."""
        if not preprocessed["needs_llm"]:
            return None

        feedback_block = (
            f"\nPREVIOUS TAGS REJECTED — FEEDBACK: {feedback}\n"
            "Address this feedback directly when selecting/rejecting tags this time; "
            "treat it as a correction, not just extra context.\n"
            if feedback else ""
        )

        if preprocessed["source"] == "inferred_from_description":
            text_block = f"""No design copy available. Extract any style, aesthetic, fit, texture, or occasion
tags you can infer from this product description instead. Be conservative — only tag
what the description clearly implies. Do not invent attributes.

PRODUCT DESCRIPTION:
{preprocessed['design_copy']}"""
        else:
            text_block = f"""DESIGN COPY:
{preprocessed['design_copy']}

PRODUCT CONTEXT: {preprocessed['product_description']}"""

        prompt = f"""Match the text below against the approved tag vocabulary.
{feedback_block}
{text_block}

APPROVED VOCABULARY (every "label" you output MUST be copied character-for-character
from one of these lists — never paraphrase, combine, shorten, or invent a label.
E.g. copy says "rugged minimalism" and "modern, not boxy" -> emit the vocabulary
terms "minimalist" and "modern classic", NOT "rugged minimalism" or "modern"):
{taxonomy_context}

PAST CORRECTIONS: {memory_context}

TASKS:
1. Confirm or reject EACH candidate tag independently — a phrase can imply more
   than one approved term at once (e.g. "clean lines, no unnecessary bulk" can
   fit both "streamlined" and "minimalist" if both genuinely apply); don't
   collapse multiple applicable candidates into just one
2. Go clause by clause through the ENTIRE text above, not just its single
   most salient theme — mood, silhouette, and fit are usually described in
   separate sentences and each can independently earn its own tag. Add any
   MISSED tags the text implies this way, even via paraphrase — but the
   label you emit must still be the exact matching term from APPROVED
   VOCABULARY above
3. Assign confidence (0.0-1.0) and category to each
4. If nothing in APPROVED VOCABULARY genuinely fits, leave it out rather than
   inventing a label or reusing the text verbatim as the label

Respond with ONLY valid JSON:
[{{"label": "", "category": "silhouette|era|color_palette|texture|occasion|aesthetic_movement|fit_style", "confidence": 0.0, "source_phrase": ""}}]"""
        return prompt

    def postprocess(self, preprocessed: dict, llm_output: Optional[list] = None) -> list[dict]:
        """Filter by confidence threshold, validate every label against the
        approved vocabulary, dedupe (the LLM can independently confirm the
        same vocabulary term for two different source phrases — e.g.
        "minimalist" fitting both "rugged minimalism" and a separate line
        about clean design — which is correct per-phrase but must still
        collapse to one tag), sort by confidence descending. Without an LLM
        response there are no confidence scores to filter on and nothing to
        safely ship — returns an empty list rather than guessing.

        Every tag is stamped with preprocessed["source"] ("design_copy" or
        "inferred_from_description" — see preprocess()) so the Workbench UI
        can label the whole batch accordingly (AestheticTagsCard.tsx) —
        every tag in one call shares the same source, since one
        preprocess()/build_llm_context() pass only ever analyzes one text."""
        if not llm_output:
            return []

        source = preprocessed.get("source", "design_copy")
        approved = {term.lower() for term in _load_vocabulary()}

        tags: dict[str, dict] = {}
        for item in llm_output:
            if not isinstance(item, dict):
                continue
            label = item.get("label", "")
            confidence = item.get("confidence", 0.0)
            if not isinstance(confidence, (int, float)) or confidence < CONFIDENCE_THRESHOLD:
                continue
            if not label or label.lower() not in approved:
                continue
            key = label.lower()
            if key in tags and tags[key]["confidence"] >= confidence:
                continue
            tags[key] = {
                "label": label,
                "category": item.get("category", ""),
                "confidence": confidence,
                "source_phrase": item.get("source_phrase", ""),
                "source": source,
            }

        return sorted(tags.values(), key=lambda t: t["confidence"], reverse=True)
