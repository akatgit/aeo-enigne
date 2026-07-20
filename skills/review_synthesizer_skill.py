"""
Review Synthesizer Skill — Deterministic review parsing and metrics.
The LLM is ONLY called to summarize wear contexts, generate guidance text,
and identify praise/concern themes.

Sentiment is star-rating based (5/4 -> positive, 3 -> neutral, 2/1 ->
negative; unrated reviews are skipped, not guessed at) — a direct,
authoritative signal with no ambiguous case, unlike the word-counting it
replaced, so it has no safety net and the LLM never touches it.

Safety net: code extraction is otherwise always primary, but sizing/wear
context/weather can each independently flag itself for a narrow LLM
fallback assist when extraction found suspiciously little despite the raw
text clearly containing relevant language — see the needs_llm_*_assist
flags in preprocess(), the SAFETY NET TASKS section build_llm_context()
assembles from them, and postprocess()'s source="code" vs
source="llm_fallback" tagging on the affected fields.
"""
import logging
import re
from collections import Counter
from typing import Optional

logger = logging.getLogger(__name__)


# ── Sizing direction patterns ──
SIZING_PATTERNS = {
    "runs_large": [
        r"runs?\s+(?:a\s+)?(?:bit\s+|slightly\s+|about\s+)?(?:0?\.?5\s+)?size[sd]?\s+large",
        r"runs?\s+(?:a\s+)?(?:bit\s+|slightly\s+|about\s+)?large", r"runs?\s+big", r"size\s+down", r"sizing\s+down",
        r"(?:half|0\.5)\s+size\s+(?:too\s+)?large", r"go\s+(?:a\s+)?(?:half\s+)?size\s+down",
        r"(?:felt|feels?)\s+(?:a\s+)?(?:bit\s+)?(?:too\s+)?big",
    ],
    "runs_small": [
        r"runs?\s+(?:a\s+)?(?:bit\s+|slightly\s+)?small",
        r"runs?\s+tight", r"size\s+up", r"sizing\s+up",
        r"(?:half|0\.5)\s+size\s+(?:too\s+)?small", r"go\s+(?:a\s+)?(?:half\s+)?size\s+up",
        r"(?:felt|feels?)\s+(?:a\s+)?(?:bit\s+)?(?:too\s+)?(?:tight|snug|small)",
        r"toes?\s+(?:were|was|felt)\s+crammed",
    ],
    "true_to_size": [
        r"true\s+to\s+size", r"fits?\s+(?:perfectly|great|well|as\s+expected)",
        r"(?:fit|size)\s+is\s+(?:accurate|perfect|spot\s+on)",
        r"fits?\s+(?:true|tts)", r"perfect\s+fit",
    ],
}

# ── Magnitude extraction ──
MAGNITUDE_PATTERNS = [
    (r"(?:full|1|one)\s+size", "1 full size"),
    (r"(?:half|0\.5|½)\s+size", "0.5 sizes"),
    (r"(?:1-2|one\s+to\s+two)\s+size", "1-2 sizes"),
    (r"(?:quarter|0\.25)\s+size", "0.25 sizes"),
]

# NEGATIVE_WORDS is no longer used for sentiment here (that's star-rating
# based now, see preprocess()) — kept only because guardrails/deterministic.py's
# check_sentiment() imports it to scan GENERATED SCHEMA text (not reviews)
# for a negative-word-ratio threshold. POSITIVE_WORDS had no such external
# dependent and was removed outright.
NEGATIVE_WORDS = {
    "terrible", "awful", "horrible", "worst", "hate", "disappointing",
    "cheap", "flimsy", "broke", "broken", "ripped", "leaked", "leaking",
    "garbage", "rubbish", "scam", "waste", "overpriced", "poor",
    "uncomfortable", "squeaks", "squeaking", "fraying", "unraveling",
    "faded", "fading", "stained", "defective",
}

# ── Wear context patterns ──
WEAR_CONTEXT_PATTERNS = {
    "hiking": r"hik(?:e|ing|ed)",
    "commuting": r"commut(?:e|ing|ed)|bike\s+commute",
    "travel": r"travel(?:ing|ed)?|trip|vacation|backpack(?:ing)?",
    "everyday wear": r"every\s?day|daily|casual|regular",
    "office": r"office|work|business|professional|presentation",
    "outdoor": r"outdoor|trail|mountain|nature",
    "gym / workout": r"gym|workout|training|exercise|run(?:ning)?",
    "date night": r"date|dinner|evening|restaurant",
    "weekend errands": r"errands?|weekend|saturday|sunday",
}

# ── Weather patterns ──
# \b-bounded — without it "heat" matches inside "overheat" ("...breathes well
# enough that I don't overheat", a review about ventilation, not weather),
# false-positiving a "heat" mention into weather_mentions.
WEATHER_PATTERNS = {
    "rain": r"\brain(?:y|ing)?\b|\bdownpour\b|\bdrizzle\b|\bwet\b",
    "snow": r"\bsnow(?:y|ing)?\b|\bsleet\b",
    "wind": r"\bwind(?:y)?\b|\bgust\b",
    "cold": r"\bcold\b|\bfreezing\b|\bwinter\b|\bfrost\b",
    "heat": r"\bheat\b|\bhot\b|\bhumid(?:ity)?\b|\bwarm\b|\bsummer\b|\d+°F",
}

# ── PII patterns for flagging ──
PII_PATTERNS = [
    (r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "email"),
    (r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "phone"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "ssn"),
    (r"\d{2,5}\s+\w+\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Court|Ct),?\s*\w+,?\s*[A-Z]{2}\s*\d{5}", "address"),
]

# ── Safety-net hint words ──
# Heuristic triggers only — deciding WHETHER to ask the LLM for a narrow
# fallback assist, never used for the extraction itself. Loose substring
# matching is intentional here (unlike the \b-bounded extraction patterns
# above): a false-positive trigger just means one unnecessary/no-op LLM
# call, but a missed trigger means a real gap silently ships uncaught.
SIZING_HINT_WORDS = ["size", "fit", "large", "small", "tight", "big", "snug", "roomy", "loose"]
WEAR_CONTEXT_HINT_WORDS = ["wore", "wearing", "use it for", "great for", "perfect for", "took it to"]
WEATHER_HINT_WORDS = [
    "weather", "rain", "snow", "cold", "warm", "hot", "wind", "wet", "dry",
    "storm", "degrees",
]


def _text_contains_any(text: str, phrases: list) -> bool:
    lowered = text.lower()
    return any(phrase.lower() in lowered for phrase in phrases)


class ReviewSynthesizerSkill:
    """Deterministic review parsing. Extracts everything code can handle.
    LLM is only called for nuanced summarization."""

    def preprocess(self, raw_reviews: Optional[str]) -> dict:
        """Parse reviews into structured data using regex and counting.
        No LLM needed for this step."""

        if not raw_reviews or not raw_reviews.strip():
            return {
                "parsed_reviews": [],
                "total_count": 0,
                "ratings": {"values": [], "average": 0, "distribution": {}},
                "sizing_signals": {
                    "counts": {"runs_large": 0, "runs_small": 0, "true_to_size": 0},
                    "direction": "true_to_size",
                    "confidence": 0.0,
                    "magnitude": "0.5 sizes",
                    "citation_count": 0,
                    "citations": [],
                },
                "sentiment": {"positive": 0.0, "neutral": 0.0, "negative": 0.0},
                "wear_contexts": [],
                "weather_mentions": [],
                "flagged_pii": [],
                # No text at all -> nothing for a safety net to detect a hint
                # keyword in, so every flag stays False (never fires on null input).
                "needs_llm_general": False,
                "needs_llm_sizing_assist": False,
                "needs_llm_context_assist": False,
                "needs_llm_weather_assist": False,
                "needs_llm": False,
            }

        # ── Step 1: Split into individual reviews ──
        reviews = self._split_reviews(raw_reviews)

        # ── Step 2: Extract ratings ──
        ratings = []
        for r in reviews:
            rating_match = re.search(r"(\d)\s*star", r["text"], re.IGNORECASE)
            if rating_match:
                r["rating"] = int(rating_match.group(1))
                ratings.append(r["rating"])

        # ── Step 3: Count sizing signals ──
        # One direction per review (first match wins, in SIZING_PATTERNS order:
        # runs_large, runs_small, true_to_size) so a review with a specific magnitude
        # mention ("half size large") isn't also double-counted as true_to_size just
        # because it contains an incidental "fits well".
        sizing_counts = {"runs_large": 0, "runs_small": 0, "true_to_size": 0}
        sizing_citations = []
        for r in reviews:
            for direction, patterns in SIZING_PATTERNS.items():
                matched = False
                for pat in patterns:
                    if re.search(pat, r["text"], re.IGNORECASE):
                        sizing_counts[direction] += 1
                        sizing_citations.append({"direction": direction, "source": r["text"][:80]})
                        matched = True
                        break
                if matched:
                    break

        # ── Step 4: Determine sizing direction ──
        sizing_result = self._determine_sizing(sizing_counts)

        # ── Safety net: sizing ──
        # Regex found nothing, but the raw text still talks about sizing —
        # code's patterns likely missed an unusual phrasing, not that sizing
        # was never discussed. Flag for a narrow LLM fallback assist rather
        # than silently reporting "true_to_size, no signal".
        needs_llm_sizing_assist = (
            sum(sizing_counts.values()) == 0 and _text_contains_any(raw_reviews, SIZING_HINT_WORDS)
        )
        if needs_llm_sizing_assist:
            logger.warning(
                "[SAFETY NET] review_synthesizer: sizing regex found 0 matches but "
                "size-related keywords detected. Flagging for LLM fallback."
            )

        # ── Step 5: Extract magnitude ──
        magnitude = "0.5 sizes"  # default
        for pat, mag in MAGNITUDE_PATTERNS:
            if re.search(pat, raw_reviews, re.IGNORECASE):
                magnitude = mag
                break

        # ── Step 6: Calculate sentiment from star ratings ──
        # 5/4 stars -> positive, 3 -> neutral, 2/1 -> negative. A review with
        # no parseable rating (r.get("rating") is None, see Step 2) is
        # skipped entirely rather than guessed at — it doesn't count toward
        # the total, so percentages are always out of the *rated* reviews.
        # Star rating is a direct, authoritative signal, unlike the
        # word-counting this replaces, so there's no ambiguous case that
        # would need an LLM fallback here.
        pos_count, neutral_count, neg_count = 0, 0, 0
        for r in reviews:
            rating = r.get("rating")
            if rating is None:
                continue
            if rating >= 4:
                pos_count += 1
            elif rating == 3:
                neutral_count += 1
            else:
                neg_count += 1

        rated_total = pos_count + neutral_count + neg_count
        if rated_total > 0:
            sentiment = {
                "positive": round(pos_count / rated_total, 2),
                "neutral": round(neutral_count / rated_total, 2),
                "negative": round(neg_count / rated_total, 2),
            }
        else:
            sentiment = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}

        # ── Step 7: Extract wear contexts ──
        contexts_found = set()
        for r in reviews:
            for ctx, pat in WEAR_CONTEXT_PATTERNS.items():
                if re.search(pat, r["text"], re.IGNORECASE):
                    contexts_found.add(ctx)

        # ── Safety net: wear context ──
        needs_llm_context_assist = (
            not contexts_found and _text_contains_any(raw_reviews, WEAR_CONTEXT_HINT_WORDS)
        )
        if needs_llm_context_assist:
            logger.warning(
                "[SAFETY NET] review_synthesizer: no wear contexts matched but "
                "usage language detected. Flagging for LLM fallback."
            )

        # ── Step 8: Extract weather mentions ──
        weather_found = set()
        for r in reviews:
            for wthr, pat in WEATHER_PATTERNS.items():
                if re.search(pat, r["text"], re.IGNORECASE):
                    weather_found.add(wthr)

        # ── Safety net: weather ──
        needs_llm_weather_assist = (
            not weather_found and _text_contains_any(raw_reviews, WEATHER_HINT_WORDS)
        )
        if needs_llm_weather_assist:
            logger.warning(
                "[SAFETY NET] review_synthesizer: no weather mentions matched but "
                "weather-related language detected. Flagging for LLM fallback."
            )

        # ── Step 9: Scan for PII ──
        flagged_pii = []
        for r in reviews:
            for pat, pii_type in PII_PATTERNS:
                for match in re.finditer(pat, r["text"]):
                    flagged_pii.append({"type": pii_type, "value": match.group(0), "review_index": r["index"]})

        # Praise/concern themes are LLM-only now (see build_llm_context's
        # task 4 and postprocess) — code no longer computes them; word
        # frequency over a fixed vocabulary was a weak proxy for "themes"
        # (e.g. "great" isn't a product aspect), and the LLM can name actual
        # aspects ("packability", "zipper durability") directly.

        # needs_llm_general gates the "always" summarization tasks (sizing
        # guidance prose, comfort score, durability, praise/concern themes)
        # — enough review volume to be worth summarizing. The safety nets
        # are independent of volume (even a single thin review can trip
        # one), and each is scoped to only its own narrow fallback question
        # in build_llm_context() — see that method's SAFETY NET TASKS
        # section. needs_llm (what graph/nodes.py checks to decide whether
        # to call the LLM at all) is the OR of every reason to call it.
        needs_llm_general = len(reviews) >= 3
        return {
            "parsed_reviews": reviews,
            "total_count": len(reviews),
            "ratings": {
                "values": ratings,
                "average": round(sum(ratings) / max(len(ratings), 1), 1),
                "distribution": dict(Counter(ratings)),
            },
            "sizing_signals": {
                "counts": sizing_counts,
                "direction": sizing_result["direction"],
                "confidence": sizing_result["confidence"],
                "magnitude": magnitude,
                "citation_count": sum(sizing_counts.values()),
                "citations": sizing_citations[:5],
            },
            "sentiment": sentiment,
            "wear_contexts": sorted(contexts_found),
            "weather_mentions": sorted(weather_found),
            "flagged_pii": flagged_pii,
            "needs_llm_general": needs_llm_general,
            "needs_llm_sizing_assist": needs_llm_sizing_assist,
            "needs_llm_context_assist": needs_llm_context_assist,
            "needs_llm_weather_assist": needs_llm_weather_assist,
            "needs_llm": (
                needs_llm_general
                or needs_llm_sizing_assist
                or needs_llm_context_assist
                or needs_llm_weather_assist
            ),
        }

    def build_llm_context(self, preprocessed: dict, taxonomy_context: str, memory_context: str) -> Optional[str]:
        """Build a FOCUSED prompt from two independent sources of LLM work:
        the "always" general tasks (sizing guidance prose, comfort score,
        durability — gated on needs_llm_general, real review volume to
        summarize) and the safety-net fallback subtasks (gated on each
        needs_llm_*_assist flag from preprocess()). Only the tasks that are
        actually needed get added — a run with just one safety net firing
        and too few reviews for the general tasks sends a prompt asking
        ONLY for that one fallback, not the full task list."""

        if not preprocessed["needs_llm"]:
            return None

        general_needed = preprocessed.get("needs_llm_general", False)
        sizing_assist = preprocessed.get("needs_llm_sizing_assist", False)
        context_assist = preprocessed.get("needs_llm_context_assist", False)
        weather_assist = preprocessed.get("needs_llm_weather_assist", False)

        tasks = []
        response_fields = []

        if general_needed:
            tasks.append(
                "1. Write a 1-sentence natural-language sizing guidance (e.g., "
                '"Runs 0.5 sizes large. Consider sizing down if between sizes.")\n'
                "2. Estimate a comfort score (1-5) based on review language (praise vs concerns about comfort)\n"
                "3. Count durability-related mentions and summarize briefly\n"
                "4. Identify top 2-3 praise themes and top 1-2 concern themes from the reviews. "
                "A theme is a specific product aspect customers mention (e.g., \"packability\", "
                "\"waterproofing\", \"zipper durability\"). Not generic words like \"great\" or \"bad\" — "
                "and prefer the specific complaint/compliment actually in the text over a broad "
                "category: if a review says \"seams started leaking\", the theme is \"seam leakage\" "
                "or \"leaking seams\", not just \"durability\"; if it says \"zipper broke\", the theme "
                "is \"zipper breaking\" or \"zipper durability\", not just \"quality\"."
            )
            response_fields.extend([
                '  "sizing_guidance_text": "string",',
                '  "comfort_score": 0.0,',
                '  "durability_mentions": 0,',
                '  "durability_summary": "string",',
                '  "flagged_claims": ["string"],',
                '  "praise_themes": ["string"],',
                '  "concern_themes": ["string"],',
            ])

        safety_net_tasks = []
        if sizing_assist:
            safety_net_tasks.append(
                "- Code found 0 sizing mentions but size-related words exist. Extract "
                "sizing direction and magnitude from these reviews."
            )
            response_fields.append(
                '  "sizing_fallback": {"direction": "runs_large|runs_small|true_to_size", "magnitude": "string"},'
            )
        if context_assist:
            safety_net_tasks.append(
                "- Code found no wear contexts but usage language exists. Extract what "
                "activities/occasions reviewers mention."
            )
            response_fields.append('  "wear_contexts_fallback": ["string"],')
        if weather_assist:
            safety_net_tasks.append(
                "- Code found no weather mentions but weather-related language exists. "
                "Extract what weather conditions reviewers mention."
            )
            response_fields.append('  "weather_mentions_fallback": ["string"],')

        if safety_net_tasks:
            tasks.append(
                "SAFETY NET TASKS — code's extraction came up empty on these specific "
                "points even though the raw text suggests it shouldn't have. Only "
                "answer these narrow questions; do not re-derive anything else:\n"
                + "\n".join(safety_net_tasks)
            )

        prompt = f"""You are refining review insights. The heavy lifting is ALREADY DONE.
The following metrics were extracted by code — DO NOT recalculate them, except
where a SAFETY NET TASK below explicitly asks you to fill one in.

PRE-CALCULATED METRICS (trust these, do not override):
- Total reviews: {preprocessed['total_count']}
- Average rating: {preprocessed['ratings']['average']}
- Sizing direction: {preprocessed['sizing_signals']['direction']} ({preprocessed['sizing_signals']['magnitude']})
- Sizing confidence: {preprocessed['sizing_signals']['confidence']}
- Sentiment: {preprocessed['sentiment']}
- Wear contexts found: {preprocessed['wear_contexts']}
- Weather mentions: {preprocessed['weather_mentions']}

YOUR TASKS:
{chr(10).join(tasks)}

BRAND TERMINOLOGY:
{taxonomy_context}

PAST CORRECTIONS:
{memory_context}

REVIEW TEXT (for context only — metrics above are authoritative):
{self._truncate_reviews(preprocessed['parsed_reviews'])}

Respond with ONLY valid JSON:
{{
{chr(10).join(response_fields).rstrip(',')}
}}"""
        return prompt

    _SIZING_DIRECTIONS = {"runs_large", "runs_small", "true_to_size"}

    def postprocess(self, preprocessed: dict, llm_output: Optional[dict] = None) -> dict:
        """Merge code-extracted metrics with LLM-generated text. Sizing/wear
        context/weather stay code-authoritative EXCEPT when a safety net
        flagged the field as code-empty, in which case the LLM's fallback
        value is used and tagged source="llm_fallback" (vs source="code")
        so the UI can show which data was code-verified vs LLM-estimated.
        Sentiment is always code (star-rating based, no fallback path — see
        preprocess()). Praise/concern themes are always LLM (source="llm")
        — code no longer computes them at all."""

        sizing = preprocessed["sizing_signals"]

        sizing_fit = {
            "direction": sizing["direction"],
            "magnitude": sizing["magnitude"],
            "citation_count": sizing["citation_count"],
            "confidence": sizing["confidence"],
            "source": "code",
        }
        if preprocessed.get("needs_llm_sizing_assist") and isinstance(llm_output, dict):
            fallback = llm_output.get("sizing_fallback")
            if isinstance(fallback, dict) and fallback.get("direction") in self._SIZING_DIRECTIONS:
                sizing_fit = {
                    "direction": fallback["direction"],
                    "magnitude": fallback.get("magnitude") or sizing["magnitude"],
                    "citation_count": sizing["citation_count"],  # still 0 code-verified citations
                    "confidence": "medium",
                    "source": "llm_fallback",
                }

        sentiment = dict(preprocessed["sentiment"], source="code")

        praise_themes = llm_output.get("praise_themes", []) if isinstance(llm_output, dict) else []
        concern_themes = llm_output.get("concern_themes", []) if isinstance(llm_output, dict) else []
        praise_themes = [t for t in praise_themes if isinstance(t, str) and t.strip()] if isinstance(praise_themes, list) else []
        concern_themes = [t for t in concern_themes if isinstance(t, str) and t.strip()] if isinstance(concern_themes, list) else []

        wear_contexts = preprocessed["wear_contexts"]
        wear_contexts_source = "code"
        if preprocessed.get("needs_llm_context_assist") and isinstance(llm_output, dict):
            fallback = llm_output.get("wear_contexts_fallback")
            if isinstance(fallback, list):
                fallback = [c for c in fallback if isinstance(c, str) and c.strip()]
                if fallback:
                    wear_contexts = fallback
                    wear_contexts_source = "llm_fallback"

        weather_mentions = preprocessed["weather_mentions"]
        weather_mentions_source = "code"
        if preprocessed.get("needs_llm_weather_assist") and isinstance(llm_output, dict):
            fallback = llm_output.get("weather_mentions_fallback")
            if isinstance(fallback, list):
                fallback = [w for w in fallback if isinstance(w, str) and w.strip()]
                if fallback:
                    weather_mentions = fallback
                    weather_mentions_source = "llm_fallback"

        result = {
            "sizing_fit": sizing_fit,
            "comfort_score": llm_output.get("comfort_score", 0) if llm_output else 0,
            "durability_mentions": llm_output.get("durability_mentions", 0) if llm_output else 0,
            "wear_contexts": wear_contexts,
            "wear_contexts_source": wear_contexts_source,
            "weather_mentions": weather_mentions,
            "weather_mentions_source": weather_mentions_source,
            "sentiment": sentiment,
            "key_praise_themes": praise_themes,
            "key_praise_themes_source": "llm",
            "key_concern_themes": concern_themes,
            "key_concern_themes_source": "llm",
            "total_reviews_analyzed": preprocessed["total_count"],
            "average_rating": preprocessed["ratings"].get("average", 0),
            "flagged_review_claims": (
                [p["value"] for p in preprocessed["flagged_pii"]] +
                (llm_output.get("flagged_claims", []) if llm_output else [])
            ),
        }

        # Add LLM-generated text if available
        if llm_output:
            result["sizing_guidance_text"] = llm_output.get("sizing_guidance_text", "")
            result["durability_summary"] = llm_output.get("durability_summary", "")

        return result

    def _split_reviews(self, raw: str) -> list[dict]:
        """Split raw review text into individual reviews."""
        chunks = re.split(r"(?=Review\s+\d+)", raw, flags=re.IGNORECASE)
        reviews = []
        for i, chunk in enumerate(chunks):
            chunk = chunk.strip()
            if chunk and len(chunk) > 10:
                reviews.append({"index": i, "text": chunk})
        return reviews

    def _determine_sizing(self, counts: dict) -> dict:
        """Determine sizing direction with confidence based on agreement."""
        total = sum(counts.values())
        if total == 0:
            return {"direction": "true_to_size", "confidence": 0.0}

        max_dir = max(counts, key=counts.get)
        agreement = counts[max_dir] / total

        if agreement < 0.5:
            return {"direction": "true_to_size", "confidence": round(agreement, 2)}

        confidence = "high" if agreement >= 0.7 and total >= 5 else "medium" if agreement >= 0.5 else "low"
        if total < 5:
            confidence = "low"

        return {"direction": max_dir, "confidence": confidence}

    def _truncate_reviews(self, reviews: list, max_chars: int = 2000) -> str:
        """Truncate review text to fit context window."""
        text = "\n".join(r["text"][:200] for r in reviews)
        return text[:max_chars]
