"""
AEO Content Enrichment Engine — self-correct: skill-first violation repair.

Two steps, in order:
    1. apply_code_fixes()  — regex-strip the 4 deterministic categories
       (PII, profanity, competitor names, superlative phrases), reusing the
       exact same pattern sources Pass 1 (guardrails.deterministic) checks
       against. Zero LLM.
    2. run_llm_fix()       — only for whatever's left after step 1 (things
       code structurally can't judge, e.g. health-claim framing, tone,
       hallucination). Called with ONLY the remaining violations, never the
       ones code already resolved for free.

compute_schema_diff() is a third, separate piece: not a correction step
itself, but the audit trail for what steps 1/2 together actually changed —
see its own docstring. graph/nodes.py's self_correct_node wires all three
together, increments retry_count, and persists the pre-correction violations
+ this diff onto the run (see that module for the full step list).
"""
import json
import re
from typing import Optional

from skills.review_synthesizer_skill import PII_PATTERNS
from graph.llm import call_llm, llm_call
from prompts.templates import SELF_CORRECT_LLM

from .deterministic import PROFANITY_DENYLIST, _load_legal_rules, _get_rule, _iter_text_fields


def _cleanup_whitespace(text: str) -> str:
    """After stripping matched phrases, collapse the resulting run-on spaces
    and stray space-before-punctuation rather than leaving visibly mangled text."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text


def _fix_text(text: str, competitor_patterns: list[str], superlative_patterns: list[str]) -> str:
    for pattern, _pii_type in PII_PATTERNS:
        text = re.sub(pattern, "", text)
    for word in PROFANITY_DENYLIST:
        text = re.sub(rf"\b{re.escape(word)}\b", "", text, flags=re.IGNORECASE)
    for pattern in competitor_patterns:
        text = re.sub(re.escape(pattern), "", text, flags=re.IGNORECASE)
    for pattern in superlative_patterns:
        text = re.sub(re.escape(pattern), "", text, flags=re.IGNORECASE)
    return _cleanup_whitespace(text)


def _map_text_fields(value, fn):
    """Rebuild a JSON-LD value with every string leaf passed through fn(),
    skipping @context/@type/@id structural keys — mirrors
    guardrails.deterministic._iter_text_fields, but reconstructs rather than
    just reading. Returns a new structure; never mutates the input."""
    if isinstance(value, str):
        return fn(value) if value.strip() else value
    if isinstance(value, dict):
        return {key: (v if key.startswith("@") else _map_text_fields(v, fn)) for key, v in value.items()}
    if isinstance(value, list):
        return [_map_text_fields(item, fn) for item in value]
    return value


def apply_code_fixes(schema: dict) -> dict:
    """Step 1: strip PII, profanity, competitor names, and superlative
    phrases from every text field. Returns a new schema; does not mutate
    the input."""
    rules = _load_legal_rules()
    competitor_patterns = _get_rule(rules, "LC-003").get("patterns", [])
    superlative_patterns = _get_rule(rules, "LC-002").get("patterns", [])

    return _map_text_fields(schema, lambda text: _fix_text(text, competitor_patterns, superlative_patterns))


def run_llm_fix(schema: dict, remaining_violations: list[dict]) -> Optional[dict]:
    """Step 2: ask the LLM to fix ONLY `remaining_violations` — issues code
    couldn't touch. Returns the corrected schema, or None if the LLM is
    unavailable or its response doesn't parse as a schema-shaped dict, in
    which case the caller should keep the step-1 (code-fixed) schema as-is."""
    if not remaining_violations:
        return None

    prompt = SELF_CORRECT_LLM.format(
        remaining_violations=json.dumps(remaining_violations, indent=2),
        schema=json.dumps(schema, indent=2),
    )
    with llm_call("guardrails.self_correct"):
        response = call_llm(prompt)

    if isinstance(response, dict) and response.get("@type"):
        return response
    return None


def compute_schema_diff(before: dict, after: dict) -> list[dict]:
    """Field-level audit trail of what apply_code_fixes()/run_llm_fix()
    actually changed, restricted to text fields (same _iter_text_fields walk
    Pass 1 uses, so field_path lines up with guardrail_violations' — e.g.
    "$.description"). Walks the UNION of field paths present in `before` and
    `after`, not just one side, so a field that got stripped down to nothing
    (before had text, after is empty — _iter_text_fields skips empty strings)
    still shows up as a change rather than silently disappearing. Only
    entries whose text actually differs are included."""
    before_fields = dict(_iter_text_fields(before))
    after_fields = dict(_iter_text_fields(after))

    changes = []
    for field_path in dict.fromkeys([*before_fields, *after_fields]):
        before_text = before_fields.get(field_path, "")
        after_text = after_fields.get(field_path, "")
        if before_text != after_text:
            changes.append({"field_path": field_path, "before": before_text, "after": after_text})
    return changes
