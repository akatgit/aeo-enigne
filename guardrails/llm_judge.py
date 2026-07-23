"""
AEO Content Enrichment Engine — Guardrail Pass 2: LLM brand-safety judge.

Runs AFTER Pass 1 (guardrails/deterministic.py). Pass 1 already caught PII,
profanity, legal terms, and competitor mentions deterministically and for
free — Pass 2 exists only for the four things code structurally cannot judge:
    1. Tone          — does the schema match brand voice?
    2. Hallucination  — is every claim traceable to source data?
    3. Negative framing — technically accurate but positions the product badly?
    4. Coherence      — contradictions within the schema itself?

Uses the existing prompts.templates.LLM_JUDGE template — already short and
scoped to exactly these four checks, telling the model up front what
Pass 1 already covers so it doesn't waste the call re-deriving that. The LLM
gets three things: the generated JSON-LD, a brief structured summary of the
source inputs (not the raw text — see build_source_summary), and the brand
taxonomy's style-descriptor section (the closest thing to a "voice guide" in
brand_taxonomy.json).

Violations come back in the same {check_type, field_path, description,
severity} shape as Pass 1's, via guardrails.deterministic's format.
"""
import json
from pathlib import Path

from graph.llm import call_llm, llm_call
from prompts.templates import LLM_JUDGE

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BRAND_TAXONOMY_PATH = DATA_DIR / "brand_taxonomy.json"


def load_brand_voice_context() -> str:
    """style_descriptors (approved terms, and avoided ones with the reason
    each is off-voice) is the taxonomy's closest thing to a brand voice guide.
    Public — also used by api/main.py's POST /api/run/{run_id}/suggest-fix
    (the Control Room's "Fix with AI" button) for the same brand-voice
    grounding this module's own judge prompt uses."""
    taxonomy = json.loads(BRAND_TAXONOMY_PATH.read_text(encoding="utf-8"))
    return json.dumps(taxonomy.get("style_descriptors", {}), indent=2)


def build_source_summary(state: dict) -> str:
    """A brief, structured summary of Phase 1 outputs — not the raw source
    text — so the judge can spot claims that aren't traceable to anything
    without re-reading what the deterministic pass already had access to."""
    migrated = state.get("migrated_fields") or {}
    reviews = state.get("review_insights") or {}
    tags = state.get("multimodal_tags") or []
    sizing = reviews.get("sizing_fit") or {}

    lines = [
        f"Category: {migrated.get('category') or 'unknown'}",
        f"Material: {migrated.get('material') or 'not specified'}",
        f"Color: {migrated.get('color') or 'not specified'}",
        f"Reviews analyzed: {reviews.get('total_reviews_analyzed', 0)} "
        f"(avg rating {reviews.get('average_rating', 0)})",
        f"Sizing signal: {sizing.get('direction', 'unknown')} ({sizing.get('magnitude', 'n/a')})",
        f"Wear contexts mentioned in reviews: {', '.join(reviews.get('wear_contexts', [])) or 'none'}",
        f"Weather mentions in reviews: {', '.join(reviews.get('weather_mentions', [])) or 'none'}",
        f"Aesthetic tags: {', '.join(t.get('label', '') for t in tags) or 'none'}",
    ]
    return "\n".join(lines)


def run_llm_judge(schema: dict, state: dict) -> list[dict]:
    """Call the LLM brand-safety judge on `schema`. Returns [] if the judge
    passes it clean, if the LLM is unavailable, or if its response can't be
    parsed — Pass 2 is best-effort enrichment on top of Pass 1's hard
    guarantees, never a hard dependency for the pipeline to keep running."""
    prompt = LLM_JUDGE.format(
        schema=json.dumps(schema, indent=2),
        source_summary=build_source_summary(state),
        taxonomy_context=load_brand_voice_context(),
    )

    with llm_call("guardrails.llm_judge"):
        response = call_llm(prompt)
    if not isinstance(response, dict):
        return []

    raw_violations = response.get("violations")
    if not isinstance(raw_violations, list):
        return []

    violations = []
    for v in raw_violations:
        if not isinstance(v, dict):
            continue
        violations.append({
            "check_type": v.get("check_type") or "llm_judge",
            "field_path": v.get("field_path") or "$",
            "description": v.get("description", ""),
            "severity": v.get("severity") or "moderate",
        })
    return violations
