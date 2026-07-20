"""
Multi-Modal Tagger Skill — deterministic vocabulary loading, candidate
pre-matching, and output validation. The LLM does the actual tagging: it
confirms/rejects code's candidates, catches tags implied by paraphrased
language code's exact-match scan can't see (e.g. design copy saying
"technical minimalism" implies the approved term "minimalist"), and assigns
confidence + category. Code never assigns confidence scores itself and never
lets an unapproved label through — that's what postprocess() enforces.
"""
import json
import re
from pathlib import Path
from typing import Optional

TAXONOMY_PATH = Path(__file__).resolve().parent.parent / "data" / "brand_taxonomy.json"

CONFIDENCE_THRESHOLD = 0.4

# Where each category's approved terms live in brand_taxonomy.json, and the
# default category code assigns a candidate before the LLM (which sees the
# full category enum: silhouette|era|color_palette|texture|occasion|
# aesthetic_movement|fit_style) potentially recategorizes it.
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
    """Deterministic vocabulary loading + candidate pre-matching + output
    validation. Confidence scoring and non-obvious tag discovery are the
    LLM's job — see the class docstring above."""

    def preprocess(self, raw_design_copy: Optional[str], raw_product_description: str = "") -> dict:
        """Keyword-match design copy against the approved vocabulary to build
        a candidate list. Pure code — no LLM needed for this step.

        Candidates come from raw_design_copy only (product_description is
        passed through as extra context for the LLM prompt, not scanned —
        it's product spec text, not creative/aesthetic copy)."""
        design_copy = raw_design_copy or ""
        product_description = raw_product_description or ""

        if not design_copy.strip():
            return {
                "candidate_tags": [],
                "design_copy": "",
                "product_description": product_description,
                "needs_llm": False,
            }

        vocabulary = _load_vocabulary()
        candidates = []
        seen = set()
        for term, category in vocabulary.items():
            if term.lower() in seen:
                continue
            match = re.search(rf"\b{re.escape(term)}\b", design_copy, re.IGNORECASE)
            if match:
                candidates.append({"label": term, "category": category, "source_phrase": match.group(0)})
                seen.add(term.lower())

        return {
            "candidate_tags": candidates,
            "design_copy": design_copy,
            "product_description": product_description,
            # Always True once there's real design copy: code's exact-match
            # scan is a weak pre-filter, and finding the tags implied by
            # paraphrased language is the LLM's job, not an optional extra.
            "needs_llm": True,
        }

    def build_llm_context(
        self, preprocessed: dict, taxonomy_context: str, memory_context: str,
        feedback: Optional[str] = None,
    ) -> Optional[str]:
        """Minimal prompt: code's candidates + the raw copy + the approved
        vocabulary constraint. The LLM confirms/rejects candidates, adds any
        it caught that code's exact-match scan missed, and assigns
        confidence + category to everything.

        feedback is set only on a POST /api/rerun/{run_id} call (a
        merchandiser rejected the previous run and typed a reason) — see
        graph/pipeline.py's AEOState docstring."""
        if not preprocessed["needs_llm"]:
            return None

        candidate_labels = [c["label"] for c in preprocessed["candidate_tags"]]

        feedback_block = (
            f"\nPREVIOUS TAGS REJECTED — FEEDBACK: {feedback}\n"
            "Address this feedback directly when selecting/rejecting tags this time; "
            "treat it as a correction, not just extra context.\n"
            if feedback else ""
        )

        prompt = f"""Match the design copy below against the approved tag vocabulary.
{feedback_block}
CANDIDATE TAGS (pre-identified by code): {candidate_labels}

DESIGN COPY:
{preprocessed['design_copy']}

PRODUCT CONTEXT: {preprocessed['product_description']}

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
2. Go clause by clause through the ENTIRE design copy, not just its single
   most salient theme — mood, silhouette, and fit are usually described in
   separate sentences and each can independently earn its own tag. Add any
   MISSED tags the copy implies this way, even via paraphrase — but the
   label you emit must still be the exact matching term from APPROVED
   VOCABULARY above
3. Assign confidence (0.0-1.0) and category to each
4. If nothing in APPROVED VOCABULARY genuinely fits a piece of copy, leave it out
   rather than inventing a label or reusing copy text verbatim as the label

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
        safely ship — returns an empty list rather than guessing."""
        if not llm_output:
            return []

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
            }

        return sorted(tags.values(), key=lambda t: t["confidence"], reverse=True)
