"""Optional AI-generated plain-language summary of an already-computed result.

Off unless ANTHROPIC_API_KEY is set (and the `anthropic` package is installed).
The model only sees the symptom names and our own model's output: no personal
data, no free text. It is told not to add conditions, and a summary that names
one of our conditions that is not in the result is thrown away. Any error,
timeout or refusal returns None, so the app behaves exactly as without a key.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping

from healthtrack.service import CheckResult

log = logging.getLogger(__name__)

MODEL = "claude-opus-5-5"
TIMEOUT_SECONDS = 20.0
MAX_TOKENS = 2000  # includes the model's (always-on) thinking; the answer itself is ~3 sentences

SYSTEM_PROMPT = """\
You explain the output of a demo symptom checker to a patient in plain language.
Write 2 or 3 short sentences, no lists and no headings.
Only mention conditions that appear in the result you are given; never suggest any other condition or diagnosis.
Do not give treatment or medication advice. Make clear this is not a diagnosis and suggest talking to a healthcare provider.
If the result contains urgent alerts, start by telling the reader to seek urgent medical help."""


def build_prompt(result: CheckResult) -> str:
    """The only data sent to the LLM: symptom names and our model's output."""
    lines = [f"Symptoms entered: {', '.join(result.known)}"]
    if result.ruled_out:
        lines.append(f"Symptoms the user does not have: {', '.join(result.ruled_out)}")
    lines.append("Ranked conditions from the model:")
    for p in result.predictions:
        reasons = ", ".join(result.reasons.get(p.condition, [])) or "none listed"
        lines.append(f"- {p.condition}: {p.confidence:.0%} match (mainly because of: {reasons})")
    if result.alerts:
        lines.append("Urgent alerts: " + " ".join(alert.message for alert in result.alerts))
    return "\n".join(lines)


def mentions_other_conditions(text: str, allowed: Iterable[str], all_conditions: Iterable[str]) -> bool:
    """True if `text` names one of our known conditions that is not in `allowed`."""
    lowered = text.lower()
    allowed_set = {c.lower() for c in allowed}
    return any(c.lower() in lowered for c in all_conditions if c.lower() not in allowed_set)


class LLMExplainer:
    def __init__(self, client, all_conditions: Iterable[str], model: str = MODEL):
        self._client = client
        self._all_conditions = list(all_conditions)
        self._model = model

    def summarize(self, result: CheckResult) -> str | None:
        """A 2-3 sentence summary, or None if unavailable for any reason."""
        if not result.ok:
            return None
        try:
            response = self._client.beta.messages.create(
                model=self._model,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_prompt(result)}],
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # retry on a substitute model if the request is declined for policy reasons
            )
        except Exception:  # network, timeout, auth, rate limit, SDK errors: the summary is optional
            log.warning("AI summary unavailable", exc_info=True)
            return None

        if response.stop_reason != "end_turn":  # refusal, max_tokens, ... -> show nothing rather than a partial answer
            return None
        text = " ".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            return None
        if mentions_other_conditions(text, [p.condition for p in result.predictions], self._all_conditions):
            log.warning("AI summary discarded: it named a condition outside the result")
            return None
        return text


def create_explainer(all_conditions: Iterable[str], env: Mapping[str, str] = os.environ) -> LLMExplainer | None:
    """An explainer if ANTHROPIC_API_KEY is set and the SDK is installed, else None."""
    if not env.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        log.warning("ANTHROPIC_API_KEY is set but the anthropic package is not installed")
        return None
    client = anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"], timeout=TIMEOUT_SECONDS, max_retries=0)
    return LLMExplainer(client, all_conditions)
