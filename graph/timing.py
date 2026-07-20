"""
AEO Content Enrichment Engine — LLM-vs-skill timing instrumentation.

Wraps call_llm() everywhere a module holds its own imported reference to it
(graph/nodes.py's node functions, guardrails/llm_judge.py's Pass 2 judge,
and guardrails/self_correct.py's LLM fix step each did `from graph.llm
import call_llm`, binding their own name — patching graph.llm.call_llm
itself wouldn't reach any of those already-bound references) so the time
spent in the LLM code path can be measured and subtracted from wall-clock
pipeline time to get skill-only time. Used by demo.py's stakeholder report
and api/main.py's POST /api/batch runner to log per-product skill-vs-LLM
time — the data that shows skills are fast and the LLM is the slow part.

Thread-safety note: LangGraph's compiled graph runs the Phase 1 fan-out
(seo_migrator/review_synthesizer/multimodal_tagger) concurrently, on worker
threads it manages internally — there's no hook to scope measurement to
"this one invoke() call" across those threads, so the running total here is
one process-wide counter behind a lock, not a per-invocation one.
run_pipeline_with_timing()'s before/after delta is exact for the way both
callers actually use it (one pipeline.invoke() at a time — demo.py runs its
3 products sequentially, and the batch runner processes one product per
call), but can show cross-talk if two invoke() calls are genuinely in
flight at the same moment (e.g. two POST /api/batch requests processing
concurrently). Good enough for a diagnostic metric; not a billing-grade one.
"""
import threading
import time

_lock = threading.Lock()
_llm_seconds = 0.0
_installed = False


def install() -> None:
    """Idempotent — safe to call from every entry point that wants timing
    (demo.py, api/main.py) without double-wrapping call_llm."""
    global _installed
    if _installed:
        return

    import graph.nodes as nodes_module
    import guardrails.llm_judge as llm_judge_module
    import guardrails.self_correct as self_correct_module

    real_call_llm = nodes_module.call_llm

    def _timed(prompt):
        global _llm_seconds
        t0 = time.perf_counter()
        try:
            return real_call_llm(prompt)
        finally:
            elapsed = time.perf_counter() - t0
            with _lock:
                _llm_seconds += elapsed

    nodes_module.call_llm = _timed
    llm_judge_module.call_llm = _timed
    self_correct_module.call_llm = _timed
    _installed = True


def _elapsed_llm_seconds() -> float:
    with _lock:
        return _llm_seconds


def run_pipeline_with_timing(pipeline, initial_state: dict) -> tuple[dict, float, float]:
    """Invoke a compiled pipeline once. Returns (result, skill_seconds, llm_seconds)."""
    install()
    llm_before = _elapsed_llm_seconds()
    t0 = time.perf_counter()
    result = pipeline.invoke(initial_state)
    total = time.perf_counter() - t0
    llm_time = _elapsed_llm_seconds() - llm_before
    skill_time = max(total - llm_time, 0.0)
    return result, skill_time, llm_time
