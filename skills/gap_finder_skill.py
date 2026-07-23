"""
Gap Finder Skill — LLM-first coverage assessment, code-owned severity/structure.

Whether an intent is COVERED or a GAP now takes real language understanding
— code's old field-presence checks couldn't tell that "DWR coating" implies
weather suitability without an explicit weather field, or that a review
saying "wore it to work with a button-down" answers occasion_context without
the literal word "office". The LLM assesses coverage per intent (see
build_llm_context()); code still owns everything structural and
deterministic: the intent checklist itself, severity rules
(severity_if_missing), the gap dict shape, coverage_summary counting, and
(unchanged) suggested_fill generation.

Two LLM round trips happen per run, orchestrated by graph/nodes.py's
gap_finder_node (like self_correct_node, this one deviates from the plain
3-step pattern): first the coverage assessment (build_llm_context() /
postprocess() here), then — only for gaps severity rules marked
critical/moderate — the existing suggested_fill generation
(build_fill_context() / apply_fill_suggestions() here, unchanged logic from
before this refactor, just renamed so the method names don't collide).
"""
import logging
from typing import Optional

logger = logging.getLogger(__name__)


# ── Conversational intent checklist ──
# description is what goes to the LLM for coverage assessment;
# severity_if_missing is the deterministic rule code applies to a "gap"
# verdict. The other per-intent keys (satisfied_by, text_keywords, etc.)
# are no longer read by any code path — coverage is the LLM's call now —
# but are kept here rather than stripped out.
INTENT_CHECKLIST = {
    "weather_suitability": {
        "description": "Can I wear this in rain/cold/heat?",
        "satisfied_by": [
            ("review_insights", "weather_mentions"),     # non-empty list
            ("review_insights", "wear_contexts"),        # contains weather-related contexts
            ("migrated_fields", "material"),              # weather-related material (DWR, waterproof)
        ],
        "weather_keywords": ["rain", "snow", "wind", "cold", "heat", "waterproof", "DWR", "water-resistant"],
        "severity_if_missing": "moderate",
    },
    "occasion_context": {
        "description": "Is this for work/hiking/date night/everyday?",
        "satisfied_by": [
            ("review_insights", "wear_contexts"),        # non-empty list
            ("multimodal_tags", "_any_occasion_tag"),     # tags with category='occasion'
        ],
        "severity_if_missing": "moderate",
    },
    "body_type_fit": {
        "description": "Will this work for my body type?",
        # Sizing direction (runs large/small) does NOT answer this — it says nothing about
        # petite/plus/tall/broad-shouldered fit. No current source captures that, so this
        # is effectively always a gap until body-context data exists (see additional_check).
        "satisfied_by": [],
        "additional_check": "needs_body_context_beyond_sizing",
        "severity_if_missing": "moderate",
    },
    "care_instructions": {
        "description": "How do I wash/maintain this?",
        "satisfied_by": [
            ("migrated_fields", "care_instructions"),
        ],
        "text_keywords": ["wash", "dry clean", "iron", "hand wash", "machine wash", "tumble dry"],
        "severity_if_missing": "critical",
    },
    "styling_suggestions": {
        "description": "What do I pair this with?",
        "satisfied_by": [
            ("multimodal_tags", "_any_tag"),              # having style tags implies some styling context
        ],
        "text_keywords": ["pair with", "style with", "goes with", "wear with", "layer with"],
        "severity_if_missing": "nice_to_have",
    },
    "durability_longevity": {
        "description": "How long will this last?",
        "satisfied_by": [
            ("review_insights", "durability_mentions"),  # count > 0
        ],
        "severity_if_missing": "moderate",
    },
    "price_value": {
        "description": "Is this worth the money?",
        "satisfied_by": [],  # rarely covered, usually a gap
        "text_keywords": ["worth", "value", "price", "investment"],
        "severity_if_missing": "nice_to_have",
    },
    "seasonal_relevance": {
        "description": "Is this a summer/winter/transitional piece?",
        "satisfied_by": [
            ("review_insights", "weather_mentions"),
            ("multimodal_tags", "_any_season_tag"),
        ],
        "severity_if_missing": "nice_to_have",
    },
    "activity_context": {
        "description": "Can I wear this to the gym/hiking/running?",
        "satisfied_by": [
            ("review_insights", "wear_contexts"),
        ],
        "severity_if_missing": "moderate",
    },
    "comparison_context": {
        "description": "How does this compare to similar products?",
        "satisfied_by": [],  # almost never covered without explicit comparison data
        "severity_if_missing": "nice_to_have",
    },
}

_VALID_STATUSES = {"covered", "gap", "weakly_covered"}


class GapFinderSkill:
    """LLM assesses coverage per intent; code owns the checklist, severity
    rules, gap structure, and coverage counting — see module docstring."""

    def preprocess(
        self,
        migrated_fields: dict | None,
        review_insights: dict | None,
        multimodal_tags: list | None,
        raw_product_description: str = "",
    ) -> dict:
        """Collect Phase 1 outputs and the intent list for the LLM to assess
        against. No coverage decision happens here — that requires reading
        meaning, not just checking field presence, so it's the LLM's job
        now (see build_llm_context())."""

        p1_outputs = {
            "migrated_fields": migrated_fields or {},
            "review_insights": review_insights or {},
            "multimodal_tags": multimodal_tags or [],
        }
        intent_list = {key: spec["description"] for key, spec in INTENT_CHECKLIST.items()}

        return {
            "p1_outputs": p1_outputs,
            "intent_list": intent_list,
            "raw_product_description": raw_product_description or "",
            # Always True: there are always 10 intents to assess, and
            # assessing them is now entirely the LLM's job — there's no
            # code-only path that resolves any of them on its own anymore.
            "needs_llm": True,
        }

    def build_llm_context(self, preprocessed: dict, taxonomy_context: str, memory_context: str) -> Optional[str]:
        """Coverage-assessment prompt: for each of the 10 conversational
        intents, ask the LLM whether Phase 1 outputs + the product
        description cover it — checking MEANING, not just field presence."""

        if not preprocessed["needs_llm"]:
            return None

        intents_block = "\n".join(
            f"- {key}: {desc}" for key, desc in preprocessed["intent_list"].items()
        )

        prompt = f"""Here are outputs from 3 extraction nodes and the product description.
For EACH of these {len(preprocessed['intent_list'])} intents, determine if it's COVERED or a GAP.
Check MEANING not just field presence — e.g. "DWR coating" implies weather
suitability even without an explicit weather field, and a review mentioning
wearing the product to work implies occasion_context even without the word
"office".

INTENTS:
{intents_block}

EXTRACTION NODE OUTPUTS:
- migrated_fields: {preprocessed['p1_outputs']['migrated_fields']}
- review_insights: {preprocessed['p1_outputs']['review_insights']}
- multimodal_tags: {preprocessed['p1_outputs']['multimodal_tags']}

PRODUCT DESCRIPTION:
{preprocessed['raw_product_description'][:500]}

BRAND TERMINOLOGY:
{taxonomy_context}

PAST GAP CORRECTIONS:
{memory_context}

For each intent, decide one status:
- "covered": clearly addressed by the data above, directly or by clear implication
- "weakly_covered": touched on, but thin (e.g. a single passing mention) — real
  signal, but not strong enough to call fully answered
- "gap": not addressed at all, even by implication

Respond with ONLY valid JSON, one entry per intent:
[{{"intent": "string", "status": "covered|gap|weakly_covered"}}]"""
        return prompt

    def postprocess(self, preprocessed: dict, llm_output: Optional[list] = None) -> list:
        """Apply code's severity rules (deterministic, from
        INTENT_CHECKLIST) to the LLM's coverage assessment and build the
        gaps list. An intent the LLM didn't return a valid verdict for
        (missing response, malformed item, unrecognized status) defaults to
        "gap" at its checklist severity — never silently treated as
        covered, since that would hide a real gap from a merchandiser."""

        status_by_intent = {}
        if isinstance(llm_output, list):
            for item in llm_output:
                if not isinstance(item, dict):
                    continue
                intent = item.get("intent")
                status = item.get("status")
                if intent in INTENT_CHECKLIST and status in _VALID_STATUSES:
                    status_by_intent[intent] = status

        missing = [k for k in INTENT_CHECKLIST if k not in status_by_intent]
        if missing:
            logger.warning(
                "gap_finder: no valid coverage verdict for %s; defaulting to 'gap'.", missing,
            )

        covered = []
        gaps = []
        for intent_key, intent_spec in INTENT_CHECKLIST.items():
            status = status_by_intent.get(intent_key, "gap")

            if status == "covered":
                covered.append(intent_key)
                continue

            if status == "weakly_covered":
                covered.append(intent_key)
                gaps.append({
                    "gap_type": intent_key,
                    "description": intent_spec["description"],
                    "severity": "nice_to_have",
                    "suggested_fill": None,
                    "already_covered_by": "weakly covered by available data — consider strengthening",
                })
            else:  # "gap"
                gaps.append({
                    "gap_type": intent_key,
                    "description": intent_spec["description"],
                    "severity": intent_spec["severity_if_missing"],
                    "suggested_fill": None,  # filled by apply_fill_suggestions() when severe enough
                    "already_covered_by": None,
                })

        # Stashed onto preprocessed (mutated in place) rather than returned
        # directly — postprocess()'s return type is the gaps list itself
        # (semantic_gaps' actual shape, see schema_synthesis_skill.py), so
        # this is the only place get_coverage_summary(preprocessed) can
        # still find it.
        preprocessed["covered_intents"] = covered
        preprocessed["coverage_summary"] = {
            "total_intents_checked": len(INTENT_CHECKLIST),
            "covered": len(covered),
            "gaps_found": len(gaps),
        }

        return gaps

    def build_fill_context(
        self, gaps: list, taxonomy_context: str, memory_context: str,
        raw_product_description: str = "",
    ) -> Optional[str]:
        """Unchanged suggested_fill prompt (previously this skill's
        build_llm_context()) — the LLM only writes fill text for gaps code
        already decided are critical/moderate; it does not re-decide
        anything about what is or isn't a gap."""

        critical_and_moderate = [g for g in gaps if g["severity"] in ("critical", "moderate")]

        if not critical_and_moderate:
            return None

        gap_list = "\n".join(
            f"- {g['gap_type']}: {g['description']} (severity: {g['severity']})"
            for g in critical_and_moderate
        )

        prompt = f"""The following semantic gaps were identified BY CODE (do not question them).
Your ONLY job is to write a brief, factual suggested_fill for each gap.

GAPS TO FILL:
{gap_list}

PRODUCT DESCRIPTION (for context):
{raw_product_description[:500]}

BRAND TERMINOLOGY:
{taxonomy_context}

PAST GAP CORRECTIONS:
{memory_context}

RULES:
- Each fill must be 1-2 sentences max
- Only use facts from the product description. Do NOT invent attributes.
- If you cannot fill a gap from available data, set suggested_fill to null.
- Use brand-approved vocabulary only.

Respond with ONLY valid JSON:
[{{"gap_type": "string", "suggested_fill": "string or null"}}]"""
        return prompt

    def apply_fill_suggestions(self, gaps: list, llm_output: Optional[list] = None) -> list:
        """Unchanged merge logic (previously this skill's postprocess()):
        merge LLM-generated fill suggestions into the code-built gaps list."""

        # call_llm() falls back to returning the raw response text when it
        # doesn't parse as JSON (needed for schema_synthesis's plain-text
        # description) — so llm_output can be a str here instead of the list
        # this prompt asked for. isinstance guards mean that degrades to "no
        # fills applied" instead of crashing on item["gap_type"].
        if isinstance(llm_output, list):
            fill_map = {
                item["gap_type"]: item.get("suggested_fill")
                for item in llm_output
                if isinstance(item, dict) and "gap_type" in item
            }
            for gap in gaps:
                if gap["gap_type"] in fill_map:
                    gap["suggested_fill"] = fill_map[gap["gap_type"]]

        return gaps

    def get_coverage_summary(self, preprocessed: dict) -> dict:
        """Return the coverage summary for the insights panel. Only
        populated after postprocess() has run against this same preprocessed
        dict — see the note in postprocess()."""
        return preprocessed["coverage_summary"]
