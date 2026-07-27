"""
AEO Content Enrichment Engine — shared data file locations.

Single source of truth for where the taxonomy/compliance/schema source files
live. Multiple modules read these directly — not just rag/retriever.py's RAG
ingestion — because each has its own distinct, legitimate need that a
similarity-ranked RAG retrieval can't (or shouldn't) serve:

    - skills/seo_migrator_skill.py       — validates an LLM-proposed category/
                                            material/color against the FULL
                                            approved taxonomy; a RAG-retrieved
                                            subset could miss the exact term
                                            being checked.
    - skills/multimodal_tagger_skill.py  — same reasoning, validates every tag
                                            label against the FULL approved
                                            vocabulary.
    - guardrails/deterministic.py        — Pass 1 is "100% code, zero LLM"
                                            (its own docstring): a regex
                                            keyword scanner over the compliance
                                            rules' `patterns` field, nothing to
                                            do with LLM grounding at all.
    - guardrails/llm_judge.py            — Pass 2's brand-voice context
                                            deliberately wants the WHOLE
                                            style_descriptors section, not a
                                            retrieved subset — missing a
                                            relevant term via imperfect
                                            ranking is a worse failure mode
                                            here than the extra tokens.
    - api/main.py                        — the "Fix with AI" suggestion
                                            prompt's legal guidance context,
                                            same full-coverage reasoning.
    - rag/retriever.py                   — the one consumer that DOES chunk
                                            + embed these into ChromaDB, for
                                            skills that benefit from
                                            similarity-ranked retrieval
                                            instead (e.g. seo_migrator's/
                                            schema_synthesis's example-based
                                            grounding).

Each of the first five used to hardcode its own
`Path(__file__).resolve().parent.parent / "data" / "brand_taxonomy.json"`-
style constant independently. Moving the files once (into data/taxonomy/,
data/compliance/, data/schemas/) surfaced how fragile that was — six
separate places to update for what should have been one change. Every
consumer now imports its path from here instead.
"""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TAXONOMY_PATH = DATA_DIR / "taxonomy" / "brand_taxonomy.json"
COMPLIANCE_MATRIX_PATH = DATA_DIR / "compliance" / "legal_compliance_matrix.json"
SCHEMAS_DIR = DATA_DIR / "schemas"
