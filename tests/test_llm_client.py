"""
graph/llm.py's llm_call() context + current_caller()/current_temperature() —
the mechanism that scopes every real call_llm() invocation to a caller name
and (optional) temperature override, purely via contextvars rather than an
explicit call_llm(prompt, caller=...) parameter. See that module's docstring
for the full rationale; this file is the regression coverage for the
mechanism itself. Each node/guardrail call site's own choice of caller name
is exercised indirectly by tests/test_nodes.py etc. via monkeypatched
call_llm functions that assert on current_caller() from inside themselves —
see e.g. test_node_call_sites_scope_the_right_caller below for the pattern.
"""
import pytest

import graph.timing as timing_module
import guardrails.llm_judge as llm_judge_module
import guardrails.self_correct as self_correct_module
from graph import nodes as nodes_module
from graph.llm import current_caller, current_temperature, llm_call
from config import settings


def test_default_caller_and_temperature_outside_any_block():
    assert current_caller() == "unknown"
    assert current_temperature() == settings.TEMPERATURE


def test_llm_call_scopes_caller_and_default_temperature():
    with llm_call("some.caller"):
        assert current_caller() == "some.caller"
        assert current_temperature() == settings.TEMPERATURE
    assert current_caller() == "unknown"


def test_llm_call_scopes_temperature_override():
    with llm_call("some.caller", temperature=0.7):
        assert current_temperature() == 0.7
    assert current_temperature() == settings.TEMPERATURE


def test_context_resets_even_if_the_block_raises():
    with pytest.raises(ValueError):
        with llm_call("some.caller"):
            assert current_caller() == "some.caller"
            raise ValueError("boom")
    assert current_caller() == "unknown"


def test_nested_blocks_restore_the_outer_caller_on_exit():
    with llm_call("outer"):
        with llm_call("inner"):
            assert current_caller() == "inner"
        assert current_caller() == "outer"
    assert current_caller() == "unknown"


def test_propagates_through_graph_timing_wrapper(monkeypatch):
    """graph/timing.py's install() replaces nodes_module.call_llm with a
    wrapper that only ever forwards `prompt` — this must not matter, since
    the caller/temperature are read from the contextvar inside the real
    call_llm, not passed as arguments the wrapper would need to relay.

    install() has no uninstall (see its own docstring — "safe to call from
    every entry point," not written to be reversible) and _installed is a
    bare module global, so every attribute it's about to mutate is captured
    via monkeypatch.setattr FIRST — monkeypatch restores whatever value it
    captured at that point during teardown regardless of what install()
    does to it afterward, so this doesn't leave nodes_module.call_llm
    permanently wrapped for every test that runs after this one."""
    for module in (nodes_module, llm_judge_module, self_correct_module):
        monkeypatch.setattr(module, "call_llm", module.call_llm)
    monkeypatch.setattr(timing_module, "_installed", False)
    monkeypatch.setattr(timing_module, "_llm_seconds", 0.0)

    timing_module.install()

    captured = {}

    def _fake_provider_call(prompt, model, temperature):
        captured["caller"] = current_caller()
        captured["temperature"] = current_temperature()
        return '{"ok": true}'

    monkeypatch.setattr("graph.llm._call_provider", _fake_provider_call)

    with llm_call("test.through_timing", temperature=0.3):
        result = nodes_module.call_llm("a prompt")

    assert result == {"ok": True}
    assert captured == {"caller": "test.through_timing", "temperature": 0.3}


def test_node_call_sites_scope_the_right_caller(get_product, monkeypatch):
    """A monkeypatched call_llm can read current_caller()/current_temperature()
    from inside itself — proof that a specific node's real call site (not
    just the mechanism in isolation) actually scopes what it should, without
    call_llm's own signature needing to carry that information."""
    product = get_product("TEST-001")
    captured = {}

    def _capture(prompt):
        captured["caller"] = current_caller()
        captured["temperature"] = current_temperature()
        return None

    monkeypatch.setattr(nodes_module, "call_llm", _capture)

    state = {"raw_seo_meta": product["raw_seo_meta"], "raw_product_description": product["raw_product_description"]}
    nodes_module.seo_migrator_node(state)

    assert captured == {"caller": "seo_migrator", "temperature": settings.TEMPERATURE}
