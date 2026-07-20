#!/usr/bin/env python
"""
AEO Content Enrichment Engine - stakeholder demo.

Runs the full pipeline for three representative products - TEST-001 (happy
path), TEST-002 (guardrail trigger), TEST-008 (rich design copy) - and
prints a report that draws a hard line between what the DETERMINISTIC
SKILL LAYER produced (sizing, sentiment, wear contexts, gap coverage,
aesthetic tag count, guardrail Pass 1) and what the LLM contributed on top
(description prose, sizing guidance text, comfort score, guardrail Pass 2).

That split is the trust story: the skill layer already assembles a
complete, structured JSON-LD skeleton - with zero model calls - before the
LLM ever runs. The LLM's job is narrow: write prose and fill in the few
things code correctly identified it couldn't determine on its own. If no
LLM API key is configured, every LLM-authored field below will visibly say
so rather than being silently blank - the skill-layer content is exactly
as complete either way.

Usage:
    python demo.py            # run the 3-product report, then open the UI
    python demo.py --no-ui    # report only, skip launching servers/browser
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

# This is a presentation script — call_llm() and retrieve_preferences()
# both log a WARNING (with a full traceback) every time they degrade
# gracefully (no API key, ChromaDB hiccup, etc.), which is exactly the
# right behavior for a running service but clutters a live demo. Both are
# already designed to degrade without crashing (see graph/llm.py and
# memory/preference_store.py's own docstrings) — the report below reflects
# whatever they actually returned either way.
logging.disable(logging.WARNING)

ROOT_DIR = Path(__file__).resolve().parent
DEMO_DB_PATH = ROOT_DIR / "data" / "demo.db"

# Must be set before importing anything that reads config.settings (db,
# graph, guardrails, ...) — pydantic-settings reads the environment at
# import time, and this keeps the demo off the project's real
# DATABASE_URL entirely, in a throwaway file reset on every run.
os.environ["DATABASE_URL"] = f"sqlite:///{DEMO_DB_PATH}"

import db  # noqa: E402
import db.models as db_models  # noqa: E402
from graph import build_default_pipeline, build_initial_state  # noqa: E402
from graph.timing import run_pipeline_with_timing  # noqa: E402
from guardrails.deterministic import PASS1_CHECK_TYPES  # noqa: E402

DEMO_PRODUCT_IDS = ["TEST-001", "TEST-002", "TEST-008"]
BACKEND_PORT = 8000
FRONTEND_PORT = 5173

_RULE = "=" * 72


# ═══════════════════════════════════════════════════════
# Pipeline plumbing
# ═══════════════════════════════════════════════════════

def _load_products() -> list[dict]:
    data_path = ROOT_DIR / "data" / "test_data_exhaustive.json"
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    by_id = {p["_test_id"]: p for p in data["test_products"]}
    return [by_id[test_id] for test_id in DEMO_PRODUCT_IDS]


def _reset_demo_db() -> None:
    """Start every demo run from a clean database — otherwise re-running
    the script piles up duplicate products/runs and the "open the UI"
    step's run_id gets ambiguous about which run is "the" TEST-001 one."""
    if DEMO_DB_PATH.exists():
        DEMO_DB_PATH.unlink()


# ═══════════════════════════════════════════════════════
# Report printing
# ═══════════════════════════════════════════════════════

def _print_rule() -> None:
    print(_RULE)


def _print_header(text: str) -> None:
    print()
    _print_rule()
    print(text)
    _print_rule()


def _fmt_pct(ratio: float) -> str:
    return f"{round(ratio * 100)}%"


def _confidence_label(confidence) -> str:
    """sizing_fit.confidence is a string bucket ("high"/"medium"/"low")
    once there's enough signal to bucket, or a raw 0.0-1.0 float when
    there wasn't — see skills/review_synthesizer_skill.py's
    _determine_sizing(). Format whichever shape shows up."""
    if isinstance(confidence, str):
        return f"{confidence} confidence"
    return f"{round(confidence * 100)}% confidence" if confidence else "no signal"


def _not_generated(value):
    return value if value else "(not generated - no LLM configured)"


def _print_product_report(product: dict, result: dict, total_time: float, llm_time: float) -> None:
    migrated = result.get("migrated_fields") or {}
    insights = result.get("review_insights") or {}
    tags = result.get("multimodal_tags") or []
    gaps = result.get("semantic_gaps") or []
    schema = result.get("generated_schema") or {}
    jsonld = schema.get("jsonld") or {}
    violations = result.get("guardrail_violations") or []

    name = migrated.get("title") or product.get("product_id")
    category = migrated.get("category") or product.get("category", "unknown")
    _print_header(f"{name}  [{category}]")

    sizing = insights.get("sizing_fit", {})
    sentiment = insights.get("sentiment", {})

    print("SKILL-EXTRACTED (deterministic, zero LLM calls):")
    print(f"  Sizing direction     : {sizing.get('direction', 'n/a')} ({sizing.get('magnitude', 'n/a')})")
    print(f"  Sizing confidence    : {_confidence_label(sizing.get('confidence', 0.0))}")
    print(
        f"  Sentiment            : {_fmt_pct(sentiment.get('positive', 0))} positive / "
        f"{_fmt_pct(sentiment.get('negative', 0))} negative"
    )
    print(f"  Wear contexts        : {', '.join(insights.get('wear_contexts', [])) or 'none'}")
    print(f"  Aesthetic tags found : {len(tags)}")
    print(f"  Semantic gaps found  : {len(gaps)}")

    print()
    print("LLM-GENERATED (prose/polish layered on the skeleton above):")
    print(f"  Description          : {_not_generated(jsonld.get('description'))}")
    print(f"  Sizing guidance text  : {_not_generated(insights.get('sizing_guidance_text'))}")
    comfort_score = insights.get("comfort_score", 0)
    print(f"  Comfort score         : {comfort_score if comfort_score else '(not generated - no LLM configured)'}")

    print()
    code_caught = [v for v in violations if v["check_type"] in PASS1_CHECK_TYPES]
    llm_caught = [v for v in violations if v["check_type"] not in PASS1_CHECK_TYPES]
    status = "PASSED" if result.get("guardrail_status") == "passed" else "FAILED"
    print(
        f"GUARDRAILS: {status} - {len(violations)} violation(s) "
        f"({len(code_caught)} code-caught / Pass 1, {len(llm_caught)} LLM-caught / Pass 2)"
    )
    for v in violations:
        source = "code" if v["check_type"] in PASS1_CHECK_TYPES else "LLM "
        print(f"  [{source}] {v['check_type']}: {v['description'][:90]}")

    print()
    print(f"Processed in {total_time:.2f}s total ({llm_time:.2f}s in the LLM code path)")


def _print_summary(runs: list[dict]) -> None:
    _print_header("SUMMARY")
    print(f"Products processed  : {len(runs)}")

    avg_skill = sum(r["skill_time"] for r in runs) / len(runs)
    avg_llm = sum(r["llm_time"] for r in runs) / len(runs)
    avg_total = avg_skill + avg_llm

    skill_share = _fmt_pct(avg_skill / avg_total) if avg_total else "n/a"
    llm_share = _fmt_pct(avg_llm / avg_total) if avg_total else "n/a"
    print(f"Avg skill-layer time: {avg_skill:.2f}s  ({skill_share} of pipeline time)")
    print(f"Avg LLM-layer time  : {avg_llm:.2f}s  ({llm_share} of pipeline time)")
    print()
    print("The skill layer already produces complete, structured JSON-LD -")
    print("sizing, sentiment, gap coverage, guardrail checks - before any")
    print("model call happens. The LLM's job is narrow: write prose and fill")
    print("in the handful of things code correctly identified it couldn't")
    print("determine on its own. That's where the trust comes from.")


# ═══════════════════════════════════════════════════════
# UI launch
# ═══════════════════════════════════════════════════════

def _port_is_open(port: int, host: str = "localhost", timeout: float = 0.5) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_for_port(port: int, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_is_open(port):
            return True
        time.sleep(0.5)
    return False


def _ensure_backend_running():
    if _port_is_open(BACKEND_PORT):
        print(f"API backend already running on :{BACKEND_PORT}")
        return None

    print(f"Starting API backend on :{BACKEND_PORT} ...")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(BACKEND_PORT)],
        cwd=ROOT_DIR,
    )
    if not _wait_for_port(BACKEND_PORT, timeout=20):
        print(f"Warning: backend didn't come up on :{BACKEND_PORT} within 20s.")
    return proc


def _ensure_frontend_running():
    if _port_is_open(FRONTEND_PORT):
        print(f"Frontend dev server already running on :{FRONTEND_PORT}")
        return None

    frontend_dir = ROOT_DIR / "frontend"
    if not (frontend_dir / "node_modules").exists():
        print("frontend/node_modules not found - run `npm install` in frontend/ first. Skipping UI launch.")
        return None

    print(f"Starting frontend dev server on :{FRONTEND_PORT} ...")
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    proc = subprocess.Popen([npm_cmd, "run", "dev"], cwd=frontend_dir)
    if not _wait_for_port(FRONTEND_PORT, timeout=30):
        print(f"Warning: frontend dev server didn't come up on :{FRONTEND_PORT} within 30s.")
    return proc


def _open_ui(runs: list[dict]) -> None:
    _print_header("LAUNCHING UI")

    demo_run = next((r for r in runs if r["product"]["_test_id"] == "TEST-001"), runs[0])
    run_id = demo_run["result"].get("run_id")
    if not run_id:
        print("No run_id was persisted (DB write failed) - skipping UI launch.")
        return

    backend_proc = _ensure_backend_running()
    frontend_proc = _ensure_frontend_running()

    url = f"http://localhost:{FRONTEND_PORT}/workbench/{run_id}"
    print(f"Opening {url}")
    try:
        webbrowser.open(url)
    except Exception:
        print("Couldn't open a browser automatically - open the URL above manually.")

    if backend_proc or frontend_proc:
        print("Demo servers running. Press Ctrl+C to stop them and exit.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping demo servers...")
        finally:
            for proc in (backend_proc, frontend_proc):
                if proc:
                    proc.terminate()


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--no-ui", action="store_true",
        help="Print the report only - skip launching the backend/frontend and opening a browser.",
    )
    args = parser.parse_args()

    print("AEO Content Enrichment Engine - Stakeholder Demo")
    print("Where does the intelligence really come from: skills or the LLM?")

    _reset_demo_db()
    db_models.init_db()

    pipeline = build_default_pipeline()
    runs = []

    for product in _load_products():
        db.save_product({
            "product_id": product["product_id"],
            "brand": product.get("brand", ""),
            "category": product.get("category", ""),
        })

        result, skill_time, llm_time = run_pipeline_with_timing(pipeline, build_initial_state(product))
        total_time = skill_time + llm_time

        _print_product_report(product, result, total_time, llm_time)
        runs.append({
            "product": product, "result": result,
            "total_time": total_time, "llm_time": llm_time, "skill_time": skill_time,
        })

    _print_summary(runs)

    if not args.no_ui:
        _open_ui(runs)


if __name__ == "__main__":
    main()
