"""
AEO Content Enrichment Engine — LangGraph State & Pipeline
Defines the shared state schema and graph construction.
"""
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END


class AEOState(TypedDict):
    """Shared state that flows through the entire LangGraph pipeline.
    Every node reads from and writes to this state object."""

    # ── Raw Inputs (set by ingestion UI) ──
    product_id: str
    raw_seo_meta: str                          # HTML meta tags, keywords, alt-text
    raw_reviews: str                           # Customer review feed
    raw_design_copy: str                       # Lookbook / creative copy
    raw_product_description: str               # Original product description

    # Set only on a POST /api/rerun/{run_id} (rejection -> re-run with
    # feedback flow, api/main.py). Read by schema_synthesis_node and
    # multimodal_tagger_node ONLY — the two nodes whose output is prose/
    # judgment a merchandiser can meaningfully redirect. The other three
    # Phase 1/2 nodes are code/skill-based facts about the reviews/meta tags
    # themselves; feedback on a rejected schema doesn't change what a
    # review actually said, so it's never threaded to them.
    rejection_feedback: str | None

    # ── Phase 1 Outputs (parallel nodes write these) ──
    migrated_fields: dict | None               # SEO Migrator output
    review_insights: dict | None               # Review Synthesizer output
    multimodal_tags: list[dict] | None         # Multi-Modal Tagger output

    # ── Phase 2 Output (sequential — depends on Phase 1) ──
    semantic_gaps: list[dict] | None           # Gap Finder output

    # ── Phase 3 Output (synthesis) ──
    generated_schema: dict | None              # Schema Synthesis output (contains jsonld)

    # ── Guardrail State ──
    guardrail_status: str                      # "pending" | "passed" | "failed"
    guardrail_violations: list[dict]           # [{check_type, field_path, description, severity, suggested_fix}]
    retry_count: int                           # 0 or 1 (max 1 self-correct retry)

    # Set only by self_correct_node, when it actually ran — the audit trail
    # of that pass, since guardrail_check_node's SECOND run (right after
    # self_correct, per graph/pipeline.py's static edges) overwrites
    # guardrail_violations above with the POST-correction result. Absent
    # (None) when self_correct never ran (guardrails passed on the first try).
    pre_correct_violations: list[dict] | None  # guardrail_violations as they stood BEFORE this correction pass
    self_correct_changes: list[dict] | None    # [{field_path, before, after, resolved_check_types}]

    # ── Human Review State ──
    human_decision: str | None                 # "approved" | "rejected" | "override"
    human_edits: dict | None                   # Manual corrections (diff)
    approved_by: str | None                    # User ID
    approved_at: str | None                    # ISO timestamp
    run_id: str | None                         # db.enrichment_runs.id, set by human_review_node


# ═══════════════════════════════════════════════════════
# Routing function for guardrail conditional edge
# ═══════════════════════════════════════════════════════

def route_after_guardrail(state: AEOState) -> str:
    """Decide next step after guardrail check.
    - passed → human_review
    - failed + retry_count < 1 → self_correct (try once)
    - failed + retry_count >= 1 → human_review (escalate with violations)
    """
    if state["guardrail_status"] == "passed":
        return "human_review"
    elif state["retry_count"] < 1:
        return "self_correct"
    else:
        return "human_review"


# ═══════════════════════════════════════════════════════
# Graph Construction
# ═══════════════════════════════════════════════════════

def build_pipeline(nodes: dict) -> StateGraph:
    """Build the LangGraph pipeline with all nodes wired up.
    
    Args:
        nodes: dict mapping node names to callable node functions.
               Expected keys: seo_migrator, review_synthesizer, 
               multimodal_tagger, gap_finder, schema_synthesis,
               guardrail_check, self_correct, human_review
    
    Returns:
        Compiled StateGraph ready to invoke.
    """
    graph = StateGraph(AEOState)

    # Register all nodes
    graph.add_node("seo_migrator",       nodes["seo_migrator"])
    graph.add_node("review_synthesizer", nodes["review_synthesizer"])
    graph.add_node("multimodal_tagger",  nodes["multimodal_tagger"])
    graph.add_node("gap_finder",         nodes["gap_finder"])
    graph.add_node("schema_synthesis",   nodes["schema_synthesis"])
    graph.add_node("guardrail_check",    nodes["guardrail_check"])
    graph.add_node("self_correct",       nodes["self_correct"])
    graph.add_node("human_review",       nodes["human_review"])

    # ── Phase 1: Parallel fan-out from START ──
    # All three extraction nodes run simultaneously
    graph.add_edge(START, "seo_migrator")
    graph.add_edge(START, "review_synthesizer")
    graph.add_edge(START, "multimodal_tagger")

    # ── Phase 1 → Phase 2: All three converge into gap_finder ──
    # gap_finder waits for ALL Phase 1 nodes to complete
    graph.add_edge("seo_migrator",       "gap_finder")
    graph.add_edge("review_synthesizer", "gap_finder")
    graph.add_edge("multimodal_tagger",  "gap_finder")

    # ── Phase 2 → Phase 3: Sequential ──
    graph.add_edge("gap_finder", "schema_synthesis")

    # ── Phase 3 → Guardrail ──
    graph.add_edge("schema_synthesis", "guardrail_check")

    # ── Guardrail → Conditional routing ──
    graph.add_conditional_edges(
        "guardrail_check",
        route_after_guardrail,
        {
            "human_review": "human_review",
            "self_correct": "self_correct",
        }
    )

    # ── Self-correct loops back to schema_synthesis ──
    graph.add_edge("self_correct", "schema_synthesis")

    # ── Human review → END ──
    graph.add_edge("human_review", END)

    return graph.compile()
