"""
AEO Content Enrichment Engine — LLM client.

Every skill's build_llm_context() prompt asks for either a JSON object/array
or, for schema_synthesis, plain description text. call_llm() dispatches to
the provider implied by settings.LLM_MODEL (an "claude*" model name uses
Anthropic, anything else uses OpenAI), parses JSON when the response is JSON,
and otherwise falls back to returning the raw text — which is exactly what
schema_synthesis's postprocess() expects for `llm_description`.

If no real API key is configured (the .env.example placeholder, or unset)
or the call/parse fails for any reason, call_llm() logs a warning and returns
None rather than raising. Every skill's postprocess() already treats
llm_output=None as "no LLM enrichment available" and still produces complete,
valid output from the deterministic preprocess() metrics alone — an LLM
outage degrades prose quality, it never breaks the pipeline.

temperature=settings.TEMPERATURE (0.0) on both providers by default — every
prompt here asks for structured JSON or factual, source-grounded prose,
never creative writing, so the lowest-variance setting is the right default.
This does NOT make responses fully deterministic (neither provider
guarantees bit-identical output at temperature 0 across separate calls),
just much more consistent than the ~1.0 default — the two guardrail-outcome-
flakiness cases noted in this project's history (a live Pass-2 LLM judge
occasionally flagging a "clean" run, "Edit & reprocess" changing guardrail
results with unchanged inputs) trace back to running without this set.

llm_call(caller, ...): every call_llm() invocation happens inside one of
these context blocks (see graph/nodes.py, guardrails/llm_judge.py,
guardrails/self_correct.py, api/main.py's suggest_fix_endpoint) so the
caller's identity and any temperature override are known to call_llm() for
per-call logging — {caller, model, temperature, elapsed} on every real call
— and to tests, via current_caller()/current_temperature(), without needing
to inspect call_llm's own arguments. This is ambient (contextvars) rather
than an explicit call_llm(prompt, caller=...) parameter deliberately:
call_llm(prompt)'s bare signature never changes, so every existing test that
monkeypatches it with a plain `lambda prompt: ...` keeps working untouched,
and graph/timing.py's per-module call_llm wrapper (which only ever forwards
`prompt`) needs no changes either — contextvars propagate through it for
free, same as through any other nested call.
"""
import contextlib
import json
import logging
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional, Union

from config import settings

logger = logging.getLogger(__name__)

_PLACEHOLDER_OPENAI_KEY_PREFIX = "sk-your-key"


@dataclass(frozen=True)
class _CallContext:
    caller: str = "unknown"
    temperature: Optional[float] = None  # None = use settings.TEMPERATURE


_context: ContextVar[_CallContext] = ContextVar("llm_call_context", default=_CallContext())


@contextlib.contextmanager
def llm_call(caller: str, *, temperature: Optional[float] = None):
    """Scope every call_llm() made inside this block to `caller` (for
    logging, and for tests to assert against via current_caller()) and,
    optionally, a per-call temperature override — set once per node/skill
    rather than threaded through every call_llm(prompt) call site. See this
    module's docstring for why contextvars rather than an explicit
    parameter. Nests correctly (a block used inside another just shadows it
    for its own duration) but nothing in this codebase does that today."""
    token = _context.set(_CallContext(caller=caller, temperature=temperature))
    try:
        yield
    finally:
        _context.reset(token)


def current_caller() -> str:
    """The caller name set by the innermost active llm_call() block —
    "unknown" for a call_llm() invoked outside one. Exposed mainly for
    tests asserting a specific node scopes its calls correctly, without
    needing call_llm's own signature to carry it."""
    return _context.get().caller


def current_temperature() -> float:
    """The effective temperature for the innermost active llm_call() block:
    its override if one was given, else settings.TEMPERATURE."""
    ctx = _context.get()
    return settings.TEMPERATURE if ctx.temperature is None else ctx.temperature


def call_llm(prompt: Optional[str]) -> Optional[Union[dict, list, str]]:
    """Call the LLM configured via settings.LLM_MODEL and return its response,
    JSON-decoded when possible. Returns None on missing prompt/key or failure.
    caller/temperature come from the nearest enclosing llm_call() context
    (see that function's docstring) — logged on every real call so a
    misconfiguration like a missing temperature shows up in logs per-caller
    instead of being invisible until someone notices the symptom."""
    if not prompt or not prompt.strip():
        return None

    caller = current_caller()
    temperature = current_temperature()
    model = settings.LLM_MODEL

    t0 = time.perf_counter()
    try:
        raw_text = _call_provider(prompt, model, temperature)
    except Exception:
        logger.warning(
            "call_llm failed (caller=%s model=%s temperature=%.2f); continuing without LLM enrichment.",
            caller, model, temperature, exc_info=True,
        )
        return None
    finally:
        logger.info(
            "call_llm caller=%s model=%s temperature=%.2f elapsed=%.2fs",
            caller, model, temperature, time.perf_counter() - t0,
        )

    return _parse_response(raw_text)


def _call_provider(prompt: str, model: str, temperature: float) -> str:
    if model.startswith("claude"):
        return _call_anthropic(prompt, model, temperature)
    return _call_openai(prompt, model, temperature)


def _call_anthropic(prompt: str, model: str, temperature: float) -> str:
    if not settings.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured.")

    import anthropic

    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def _call_openai(prompt: str, model: str, temperature: float) -> str:
    if not settings.OPENAI_API_KEY or settings.OPENAI_API_KEY.startswith(_PLACEHOLDER_OPENAI_KEY_PREFIX):
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    import openai

    client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""


def _parse_response(text: Optional[str]) -> Optional[Union[dict, list, str]]:
    """Skill prompts ask for JSON except schema_synthesis, which asks for plain
    text. Try JSON first (stripping a ```json fence if present); if that fails,
    hand back the raw text so schema_synthesis's postprocess() still gets its
    description string."""
    if not text:
        return None

    cleaned = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return text.strip()
