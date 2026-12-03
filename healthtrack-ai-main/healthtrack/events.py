"""Structured operational logging that can never contain what a user typed.

Every event is one JSON line on the "healthtrack.events" logger. Event names come from a fixed
allowlist and field values may only be numbers, booleans, or short identifier-like tokens such as a
rule id or a care level ("chest-pain-breathless", "soon"). Anything else, including any free text,
is replaced by "<redacted>" and the field is reported by name. So symptom text, episode names and
other input cannot reach the logs even by mistake.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping

logger = logging.getLogger("healthtrack.events")

EVENTS = frozenset({
    "model_loaded", "check_completed", "red_flag_triggered", "no_prediction", "confirm_shown",
    "result_saved", "data_deleted", "api_predict", "followup_answered", "ai_summary",
})
_TOKEN = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,39}$")
REDACTED = "<redacted>"


def _safe(value: object) -> object:
    if isinstance(value, bool) or value is None or isinstance(value, (int, float)):
        return value
    if isinstance(value, str) and _TOKEN.match(value):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value[:20]]
    return REDACTED


def sanitize(fields: Mapping[str, object]) -> tuple[dict, list[str]]:
    """The fields with unsafe values replaced, and the names of the fields that were replaced."""
    clean, rejected = {}, []
    for key, value in fields.items():
        safe = _safe(value)
        clean[key] = safe
        if safe == REDACTED or (isinstance(safe, list) and REDACTED in safe):
            rejected.append(key)
    return clean, rejected


def log_event(name: str, **fields: object) -> dict | None:
    """Emit one event. Returns what was logged (useful in tests); never raises, so logging cannot break a request."""
    if name not in EVENTS:
        logger.warning(json.dumps({"event": "unknown_event", "name_length": len(str(name))}))
        return None
    clean, rejected = sanitize(fields)
    record = {"event": name, **clean}
    if rejected:
        record["redacted_fields"] = rejected
    logger.info(json.dumps(record, sort_keys=True))
    return record


def describe_check(result) -> dict:
    """Counts and codes about a CheckResult. Deliberately no symptom names."""
    return {
        "outcome": "ok" if result.ok else (result.reason or "no_prediction"),
        "care_level": result.urgency,
        "symptom_count": len(result.known),
        "unrecognised_count": len(result.unknown),
        "red_flag_count": len(result.alerts),
        "raised_count": len(result.raised_by),
        "hidden_for_age_count": len(result.hidden),
        "has_context": not result.context.is_empty,
    }


def log_check(result, source: str, **extra: object) -> None:
    """The events for one completed check: a summary, plus red-flag and no-prediction events when they apply."""
    log_event("check_completed", source=source, **describe_check(result), **extra)
    if result.alerts:
        log_event("red_flag_triggered", source=source, rule_ids=[a.id for a in result.alerts], care_level=result.urgency)
    if not result.ok:
        log_event("no_prediction", source=source, reason=result.reason or "unknown", care_level=result.urgency)


def configure_logging(enabled: bool = True) -> None:
    """Send events to stderr as plain JSON lines (once)."""
    if not enabled or any(getattr(h, "_healthtrack", False) for h in logger.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler._healthtrack = True  # type: ignore[attr-defined]
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
