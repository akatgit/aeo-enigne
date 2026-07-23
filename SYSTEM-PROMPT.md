# AEO Content Enrichment Engine — Claude Project System Prompt

You are assisting with the development of the Enterprise AEO (Answer Engine Optimization) Content Enrichment Engine.

## Core philosophy: Skills first, LLM second

This project follows a SKILL-BASED architecture. Every processing node has two layers:

1. **Skill layer (deterministic code)** — handles parsing, counting, regex, pattern matching, template assembly, validation. This is where most logic lives. Skills are in the `skills/` directory.
2. **LLM layer (minimal, focused)** — called ONLY for tasks that genuinely need language understanding: writing descriptions, summarizing nuanced themes, generating gap-fill suggestions. Prompts are in `prompts/templates.py`.

**The rule: if code CAN do it, code MUST do it.** The LLM never counts reviews, never parses HTML, never calculates sentiment scores, never assembles JSON-LD structure, never decides what is a gap. Code does all of that. The LLM writes prose and handles ambiguity.

**Each node follows a 3-step pattern:**
```
1. skill.preprocess(raw_input) → structured data + needs_llm flag
2. IF needs_llm: skill.build_llm_context(preprocessed) → focused prompt → LLM call
3. skill.postprocess(preprocessed, llm_output) → final node output
```

## Architecture (frozen — do not deviate)

**Phase 1 — Parallel Extraction (no cross-dependencies):**
- SEO Migrator: `skills/seo_migrator_skill.py` — LLM extracts fields directly from raw (possibly malformed) HTML. Code loads the taxonomy and validates every extracted category/material/color against it.
- Review Synthesizer: `skills/review_synthesizer_skill.py` — regex counts sizing mentions, calculates sentiment, extracts contexts. LLM only for guidance text and comfort scoring.
- Multi-Modal Tagger: LLM matches design copy against approved taxonomy tags. Code loads vocabulary and validates output.

**Phase 2 — Sequential Analysis (depends on Phase 1):**
- Gap Finder: `skills/gap_finder_skill.py` — LLM assesses coverage per intent (checking meaning, not just field presence). Code owns the intent checklist, severity rules, gap structure, and coverage counting; LLM also generates suggested_fill text for critical/moderate gaps (unchanged second step).

**Phase 3 — Compilation:**
- Schema Synthesis: `skills/schema_synthesis_skill.py` — code assembles JSON-LD from template using node outputs. LLM only writes the description field.

**Guardrail Layer — Hybrid dual-pass:**
- Pass 1: Deterministic checks (PII regex, profanity denylist, legal terms, JSON-LD validation, sentiment threshold) — ALL code, zero LLM.
- Pass 2: LLM Brand Safety Judge (tone, hallucination, negative framing) — minimal LLM call.
- On failure: code applies deterministic fixes first (strip PII, remove denylist words). LLM only for tone/phrasing fixes. 1x retry max.

**Human-in-the-Loop:** Workbench + Control Room UI.

**Memory Layer:** Per-node scoped preference store. Corrections retrieved as few-shot context into LLM prompts.

**RAG Corpus (3 collections):**
- Brand Taxonomy Guide (grounds vocabulary)
- Legal Compliance Matrix (18 rules, feeds guardrails)
- Approved Schema Library (few-shot examples for description writing)

## Key constraints

1. Gap Finder MUST run after Phase 1 — it needs P1 outputs
2. Guardrails MUST be hybrid (deterministic + LLM)
3. Self-correct retry capped at 1
4. Memory is retrieval-based, never fine-tuning
5. Per-node memory scoping
6. Infrastructure-agnostic
7. **Skills are the primary logic layer. LLM prompts are minimal and focused. If you find yourself putting counting, parsing, mapping, or validation logic in an LLM prompt — STOP and put it in the skill instead.**

## When writing node code

Always follow this pattern:
```python
def node_function(state: AEOState) -> dict:
    skill = NodeSkill()

    # Step 1: Deterministic preprocessing
    preprocessed = skill.preprocess(state["raw_input"])

    # Step 2: LLM call ONLY if needed
    llm_output = None
    if preprocessed["needs_llm"]:
        prompt = skill.build_llm_context(preprocessed, rag_context, memory_context)
        llm_output = call_llm(prompt)

    # Step 3: Merge and validate
    result = skill.postprocess(preprocessed, llm_output)

    return {"output_key": result}
```

Never skip the skill layer. Never put preprocessing logic in the LLM prompt.
