"""
Review Synthesizer Skill — Deterministic review parsing and metrics.
The LLM is ONLY called to summarize wear contexts and generate guidance text.
"""
import re
from collections import Counter
from typing import Optional


# ── Sizing direction patterns ──
SIZING_PATTERNS = {
    "runs_large": [
        r"runs?\s+(?:a\s+)?(?:bit\s+|slightly\s+|about\s+)?(?:0?\.?5\s+)?size[sd]?\s+large",
        r"runs?\s+large", r"runs?\s+big", r"size\s+down", r"sizing\s+down",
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

# ── Sentiment word lists (basic, extendable) ──
POSITIVE_WORDS = {
    "love", "great", "perfect", "excellent", "amazing", "best", "fantastic",
    "comfortable", "beautiful", "solid", "gorgeous", "incredible", "worth",
    "recommend", "impressed", "favorite", "wonderful", "awesome", "quality",
    "soft", "sturdy", "durable", "versatile", "stylish",
}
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
WEATHER_PATTERNS = {
    "rain": r"rain(?:y|ing)?|downpour|drizzle|wet",
    "snow": r"snow(?:y|ing)?|sleet",
    "wind": r"wind(?:y)?|gust",
    "cold": r"cold|freezing|winter|frost",
    "heat": r"heat|hot|humid(?:ity)?|warm|summer|\d+°F",
}

# ── PII patterns for flagging ──
PII_PATTERNS = [
    (r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "email"),
    (r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "phone"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "ssn"),
    (r"\d{2,5}\s+\w+\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Court|Ct),?\s*\w+,?\s*[A-Z]{2}\s*\d{5}", "address"),
]


class ReviewSynthesizerSkill:
    """Deterministic review parsing. Extracts everything code can handle.
    LLM is only called for nuanced summarization."""

    def preprocess(self, raw_reviews: str) -> dict:
        """Parse reviews into structured data using regex and counting.
        No LLM needed for this step."""

        if not raw_reviews or not raw_reviews.strip():
            return {
                "parsed_reviews": [],
                "total_count": 0,
                "ratings": {},
                "sizing_signals": {},
                "sentiment_counts": {},
                "wear_contexts": [],
                "weather_mentions": [],
                "flagged_pii": [],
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
        sizing_counts = {"runs_large": 0, "runs_small": 0, "true_to_size": 0}
        sizing_citations = []
        for r in reviews:
            for direction, patterns in SIZING_PATTERNS.items():
                for pat in patterns:
                    if re.search(pat, r["text"], re.IGNORECASE):
                        sizing_counts[direction] += 1
                        sizing_citations.append({"direction": direction, "source": r["text"][:80]})
                        break

        # ── Step 4: Determine sizing direction ──
        sizing_result = self._determine_sizing(sizing_counts)

        # ── Step 5: Extract magnitude ──
        magnitude = "0.5 sizes"  # default
        for pat, mag in MAGNITUDE_PATTERNS:
            if re.search(pat, raw_reviews, re.IGNORECASE):
                magnitude = mag
                break

        # ── Step 6: Calculate sentiment ──
        pos_count, neg_count, neutral_count = 0, 0, 0
        for r in reviews:
            words = set(re.findall(r"\b\w+\b", r["text"].lower()))
            pos = len(words & POSITIVE_WORDS)
            neg = len(words & NEGATIVE_WORDS)
            if neg > pos:
                neg_count += 1
            elif pos > neg:
                pos_count += 1
            else:
                neutral_count += 1

        total = max(len(reviews), 1)
        sentiment = {
            "positive": round(pos_count / total, 2),
            "neutral": round(neutral_count / total, 2),
            "negative": round(neg_count / total, 2),
        }

        # ── Step 7: Extract wear contexts ──
        contexts_found = set()
        for r in reviews:
            for ctx, pat in WEAR_CONTEXT_PATTERNS.items():
                if re.search(pat, r["text"], re.IGNORECASE):
                    contexts_found.add(ctx)

        # ── Step 8: Extract weather mentions ──
        weather_found = set()
        for r in reviews:
            for wthr, pat in WEATHER_PATTERNS.items():
                if re.search(pat, r["text"], re.IGNORECASE):
                    weather_found.add(wthr)

        # ── Step 9: Scan for PII ──
        flagged_pii = []
        for r in reviews:
            for pat, pii_type in PII_PATTERNS:
                for match in re.finditer(pat, r["text"]):
                    flagged_pii.append({"type": pii_type, "value": match.group(0), "review_index": r["index"]})

        # ── Step 10: Extract key themes (word frequency) ──
        praise_themes = self._extract_themes(reviews, POSITIVE_WORDS)
        concern_themes = self._extract_themes(reviews, NEGATIVE_WORDS)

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
            "praise_themes": praise_themes,
            "concern_themes": concern_themes,
            "flagged_pii": flagged_pii,
            "needs_llm": len(reviews) >= 3,  # LLM only needed if enough reviews to summarize
        }

    def build_llm_context(self, preprocessed: dict, taxonomy_context: str, memory_context: str) -> Optional[str]:
        """Build a FOCUSED prompt. The LLM receives pre-calculated metrics
        and only needs to: (1) generate natural-language sizing guidance,
        (2) summarize durability mentions, (3) flag legally risky claims."""

        if not preprocessed["needs_llm"]:
            return None

        prompt = f"""You are refining review insights. The heavy lifting is ALREADY DONE.
The following metrics were extracted by code — DO NOT recalculate them.

PRE-CALCULATED METRICS (trust these, do not override):
- Total reviews: {preprocessed['total_count']}
- Average rating: {preprocessed['ratings']['average']}
- Sizing direction: {preprocessed['sizing_signals']['direction']} ({preprocessed['sizing_signals']['magnitude']})
- Sizing confidence: {preprocessed['sizing_signals']['confidence']}
- Sentiment: {preprocessed['sentiment']}
- Wear contexts found: {preprocessed['wear_contexts']}
- Weather mentions: {preprocessed['weather_mentions']}

YOUR TASKS (only these 3):
1. Write a 1-sentence natural-language sizing guidance (e.g., "Runs 0.5 sizes large. Consider sizing down if between sizes.")
2. Estimate a comfort score (1-5) based on review language (praise vs concerns about comfort)
3. Count durability-related mentions and summarize briefly

BRAND TERMINOLOGY:
{taxonomy_context}

PAST CORRECTIONS:
{memory_context}

REVIEW TEXT (for context only — metrics above are authoritative):
{self._truncate_reviews(preprocessed['parsed_reviews'])}

Respond with ONLY valid JSON:
{{
  "sizing_guidance_text": "string",
  "comfort_score": 0.0,
  "durability_mentions": 0,
  "durability_summary": "string",
  "flagged_claims": ["string"]
}}"""
        return prompt

    def postprocess(self, preprocessed: dict, llm_output: Optional[dict] = None) -> dict:
        """Merge code-extracted metrics with LLM-generated text.
        Code metrics are authoritative — LLM cannot override them."""

        sizing = preprocessed["sizing_signals"]

        result = {
            "sizing_fit": {
                "direction": sizing["direction"],
                "magnitude": sizing["magnitude"],
                "citation_count": sizing["citation_count"],
                "confidence": sizing["confidence"],
            },
            "comfort_score": llm_output.get("comfort_score", 0) if llm_output else 0,
            "durability_mentions": llm_output.get("durability_mentions", 0) if llm_output else 0,
            "wear_contexts": preprocessed["wear_contexts"],
            "weather_mentions": preprocessed["weather_mentions"],
            "sentiment": preprocessed["sentiment"],
            "key_praise_themes": preprocessed["praise_themes"],
            "key_concern_themes": preprocessed["concern_themes"],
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

    def _extract_themes(self, reviews: list, word_set: set) -> list[str]:
        """Find most frequently mentioned theme words across reviews."""
        counter = Counter()
        for r in reviews:
            words = set(re.findall(r"\b\w+\b", r["text"].lower()))
            for w in words & word_set:
                counter[w] += 1
        return [w for w, _ in counter.most_common(5)]

    def _truncate_reviews(self, reviews: list, max_chars: int = 2000) -> str:
        """Truncate review text to fit context window."""
        text = "\n".join(r["text"][:200] for r in reviews)
        return text[:max_chars]
