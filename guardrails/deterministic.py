"""
AEO Content Enrichment Engine — Guardrail Pass 1: deterministic checks.

100% code, zero LLM. Every check is pattern matching, regex, or structural
validation against the generated JSON-LD schema. This is Pass 1 of the hybrid
guardrail layer described in SYSTEM-PROMPT.md; Pass 2 (LLM brand-safety judge
for tone/hallucination/negative framing) lives elsewhere.

Six checks, each independent and individually callable:
    1. check_pii                 — PII_PATTERNS reused from review_synthesizer_skill
    2. check_profanity           — denylist keyword match
    3. check_legal_terms         — legal_compliance_matrix.json rules with a plain
                                    keyword pattern list (health claims, superlatives,
                                    price guarantees, safety/environmental/durability
                                    claims, body shaming, gender stereotypes, allergen/
                                    origin claims, urgency manipulation)
    4. check_competitor_mentions — LC-003 specifically
    5. check_jsonld_structure    — reuses SchemaSynthesisSkill._validate_jsonld()
    6. check_sentiment           — NEGATIVE_WORDS reused from review_synthesizer_skill,
                                    flags the description if negative word share
                                    exceeds LC-018's threshold

check_legal_terms deliberately skips LC-003 (competitor_mentions), LC-004
(pii_exposure), and LC-005 (profanity): those three rules exist in the matrix
for documentation/traceability, but are each already covered by a dedicated,
more specific check above — LC-004's own patterns are a plain 5-digit ZIP
regex (far noisier than PII_PATTERNS), and LC-005's "patterns" field is a
literal placeholder ("[CONFIGURED_PROFANITY_DENYLIST]"), not usable directly.
It also skips LC-016 (llm_judge_only — Pass 2's job), LC-017 (schema_validation
— check 5's job), and LC-018 (sentiment_score — check 6's job).
"""
import json
import re
from pathlib import Path
from typing import Iterator, Optional

from skills.review_synthesizer_skill import PII_PATTERNS, NEGATIVE_WORDS
from skills.schema_synthesis_skill import SchemaSynthesisSkill

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LEGAL_MATRIX_PATH = DATA_DIR / "legal_compliance_matrix.json"

# LC-005's own "patterns" field is a placeholder, not a real word list — this is
# the actual denylist used at runtime. Deliberately small and explicit rather
# than pulling in a third-party dependency for this.
PROFANITY_DENYLIST = {
    "fuck", "fucking", "fucked", "shit", "shitty", "damn", "goddamn",
    "ass", "asshole", "bitch", "bastard", "hell", "crap",
}

# Rules with real text patterns that are each handled by a more specific check
# above rather than the generic keyword scanner (see module docstring).
_RULES_WITH_DEDICATED_CHECKS = {"LC-003", "LC-004", "LC-005"}
# Rules whose "patterns" list isn't free text to scan for (LLM-only, or driven
# by a separate mechanism entirely).
_NON_TEXT_PATTERN_TYPES = {"llm_judge_only", "schema_validation", "sentiment_score"}


def _load_legal_rules() -> list[dict]:
    return json.loads(LEGAL_MATRIX_PATH.read_text(encoding="utf-8"))["rules"]


def _get_rule(rules: list[dict], rule_id: str) -> dict:
    return next(r for r in rules if r["rule_id"] == rule_id)


def _iter_text_fields(value, path: str = "$") -> Iterator[tuple[str, str]]:
    """Walk a JSON-LD schema (or any nested dict/list) and yield (field_path, text)
    for every non-empty string, skipping @context/@type/@id structural keys."""
    if isinstance(value, str):
        if value.strip():
            yield path, value
    elif isinstance(value, dict):
        for key, sub_value in value.items():
            if key.startswith("@"):
                continue
            yield from _iter_text_fields(sub_value, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _iter_text_fields(item, f"{path}[{index}]")


_PATH_TOKEN = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def _parse_field_path(field_path: str) -> list:
    """Tokenize a field_path into path segments/indices, e.g.
    "$.additionalProperty[0].value" -> ["additionalProperty", 0, "value"].
    Pass 1's field_path is always "$"-rooted (_iter_text_fields); Pass 2 (the
    LLM judge, guardrails/llm_judge.py) doesn't reliably follow that
    convention — a bare "description" is just as likely as "$.description".
    Stripping one leading "$" before tokenizing handles both the same way."""
    if field_path.startswith("$"):
        field_path = field_path[1:]
    tokens: list = []
    for key, index in _PATH_TOKEN.findall(field_path):
        tokens.append(int(index) if index else key)
    return tokens


def get_at_path(schema: dict, field_path: str):
    """Read the value _iter_text_fields' field_path points at. Returns None if
    the path is "$" (root — not a single-field violation the Control Room's
    override editor can act on) or no longer resolves against `schema`."""
    node = schema
    for token in _parse_field_path(field_path):
        try:
            node = node[token]
        except (KeyError, IndexError, TypeError):
            return None
    return node


def set_at_path(schema: dict, field_path: str, value) -> None:
    """Write `value` at field_path, in place. No-op if the path is "$" (root)
    or doesn't resolve — same non-fixable cases get_at_path returns None for."""
    tokens = _parse_field_path(field_path)
    if not tokens:
        return
    node = schema
    try:
        for token in tokens[:-1]:
            node = node[token]
        node[tokens[-1]] = value
    except (KeyError, IndexError, TypeError):
        return


def _violation(check_type: str, field_path: str, description: str, severity: str) -> dict:
    return {
        "check_type": check_type,
        "field_path": field_path,
        "description": description,
        "severity": severity,
    }


# ═══════════════════════════════════════════════════════
# Check 1 — PII scanner
# ═══════════════════════════════════════════════════════

def check_pii(schema: dict, rules: Optional[list[dict]] = None) -> list[dict]:
    """Scan every text field for PII using PII_PATTERNS (review_synthesizer_skill)."""
    violations = []
    for field_path, text in _iter_text_fields(schema):
        for pattern, pii_type in PII_PATTERNS:
            for match in re.finditer(pattern, text):
                violations.append(_violation(
                    "pii", field_path,
                    f"{pii_type} detected in generated content: '{match.group(0)}'",
                    "critical",
                ))
    return violations


# ═══════════════════════════════════════════════════════
# Check 2 — Profanity denylist
# ═══════════════════════════════════════════════════════

def check_profanity(schema: dict, rules: Optional[list[dict]] = None) -> list[dict]:
    violations = []
    for field_path, text in _iter_text_fields(schema):
        words_found = set(re.findall(r"[a-z']+", text.lower())) & PROFANITY_DENYLIST
        for word in sorted(words_found):
            violations.append(_violation(
                "profanity", field_path,
                f"Profane language detected: '{word}'",
                "critical",
            ))
    return violations


# ═══════════════════════════════════════════════════════
# Check 3 — Legal term scanner (legal_compliance_matrix.json keyword rules)
# ═══════════════════════════════════════════════════════

def check_legal_terms(schema: dict, rules: Optional[list[dict]] = None) -> list[dict]:
    rules = rules if rules is not None else _load_legal_rules()
    violations = []

    for rule in rules:
        if rule["rule_id"] in _RULES_WITH_DEDICATED_CHECKS:
            continue
        if rule.get("pattern_type") in _NON_TEXT_PATTERN_TYPES:
            continue
        patterns = rule.get("patterns") or []
        if not patterns:
            continue

        for field_path, text in _iter_text_fields(schema):
            for pattern in patterns:
                match = re.search(re.escape(pattern), text, re.IGNORECASE)
                if match:
                    violations.append(_violation(
                        "legal_term", field_path,
                        f"{rule['rule_id']} ({rule['category']}): {rule['description']} "
                        f"— matched '{match.group(0)}'",
                        rule["severity"],
                    ))

    return violations


# ═══════════════════════════════════════════════════════
# Check 4 — Competitor brand scanner (LC-003)
# ═══════════════════════════════════════════════════════

def check_competitor_mentions(schema: dict, rules: Optional[list[dict]] = None) -> list[dict]:
    rules = rules if rules is not None else _load_legal_rules()
    rule = _get_rule(rules, "LC-003")

    violations = []
    for field_path, text in _iter_text_fields(schema):
        for pattern in rule.get("patterns", []):
            match = re.search(re.escape(pattern), text, re.IGNORECASE)
            if match:
                violations.append(_violation(
                    "competitor_mention", field_path,
                    f"{rule['rule_id']}: competitor brand mentioned — '{match.group(0)}'",
                    rule["severity"],
                ))
    return violations


# ═══════════════════════════════════════════════════════
# Check 5 — JSON-LD structural validation (LC-017)
# ═══════════════════════════════════════════════════════

def check_jsonld_structure(schema: dict, rules: Optional[list[dict]] = None) -> list[dict]:
    rules = rules if rules is not None else _load_legal_rules()
    rule = _get_rule(rules, "LC-017")

    if SchemaSynthesisSkill()._validate_jsonld(schema):
        return []
    return [_violation("jsonld_validation", "$", f"{rule['rule_id']}: {rule['description']}", rule["severity"])]


# ═══════════════════════════════════════════════════════
# Check 6 — Sentiment threshold on the description (LC-018)
# ═══════════════════════════════════════════════════════

def check_sentiment(schema: dict, rules: Optional[list[dict]] = None) -> list[dict]:
    rules = rules if rules is not None else _load_legal_rules()
    rule = _get_rule(rules, "LC-018")
    threshold = rule.get("threshold", 0.3)

    description = schema.get("description", "") if isinstance(schema, dict) else ""
    words = re.findall(r"\b[a-z']+\b", description.lower())
    if not words:
        return []

    negative_hits = [w for w in words if w in NEGATIVE_WORDS]
    negative_ratio = len(negative_hits) / len(words)
    if negative_ratio <= threshold:
        return []

    return [_violation(
        "sentiment_threshold", "$.description",
        f"{rule['rule_id']}: negative word ratio {negative_ratio:.0%} exceeds "
        f"{threshold:.0%} threshold (flagged: {', '.join(sorted(set(negative_hits)))})",
        rule["severity"],
    )]


# ═══════════════════════════════════════════════════════
# Orchestration
# ═══════════════════════════════════════════════════════

CHECKS = (
    check_pii,
    check_profanity,
    check_legal_terms,
    check_competitor_mentions,
    check_jsonld_structure,
    check_sentiment,
)

# check_types this module's checks (Pass 1) ever produce. Anything else in a
# guardrail_violations list came from Pass 2 (the LLM judge, guardrails/
# llm_judge.py) and code structurally cannot act on it. The single source of
# truth for this classification — graph/nodes.py's self_correct_node and
# db/repository.py's get_analytics() both import it from here rather than
# each hardcoding their own copy. It lives in this module (not graph/nodes.py,
# where it used to live) because graph/nodes.py imports `db`, and db needs
# this too — defining it there would make db -> graph.nodes -> db circular.
PASS1_CHECK_TYPES = {
    "pii", "profanity", "legal_term", "competitor_mention",
    "jsonld_validation", "sentiment_threshold",
}

_SEVERITY_ORDER = {"critical": 0, "moderate": 1, "advisory": 2}


def run_deterministic_checks(schema: dict) -> list[dict]:
    """Run every Pass 1 deterministic check against a generated JSON-LD schema.
    Returns the combined violation list, most severe first. An empty list means
    the schema passed Pass 1 outright."""
    rules = _load_legal_rules()
    violations = []
    for check in CHECKS:
        violations.extend(check(schema, rules))

    violations.sort(key=lambda v: _SEVERITY_ORDER.get(v["severity"], 99))
    return violations
