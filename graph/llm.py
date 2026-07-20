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
"""
import json
import logging
import re
from typing import Optional, Union

from config import settings

logger = logging.getLogger(__name__)

_PLACEHOLDER_OPENAI_KEY_PREFIX = "sk-your-key"


def call_llm(prompt: Optional[str]) -> Optional[Union[dict, list, str]]:
    """Call the LLM configured via settings.LLM_MODEL and return its response,
    JSON-decoded when possible. Returns None on missing prompt/key or failure."""
    if not prompt or not prompt.strip():
        return None

    try:
        raw_text = _call_provider(prompt)
    except Exception:
        logger.warning("LLM call failed; continuing without LLM enrichment.", exc_info=True)
        return None

    return _parse_response(raw_text)


def _call_provider(prompt: str) -> str:
    model = settings.LLM_MODEL
    if model.startswith("claude"):
        return _call_anthropic(prompt, model)
    return _call_openai(prompt, model)


def _call_anthropic(prompt: str, model: str) -> str:
    if not settings.ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured.")

    import anthropic

    client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def _call_openai(prompt: str, model: str) -> str:
    if not settings.OPENAI_API_KEY or settings.OPENAI_API_KEY.startswith(_PLACEHOLDER_OPENAI_KEY_PREFIX):
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    import openai

    client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=model,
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
