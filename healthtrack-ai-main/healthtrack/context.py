"""Optional details about the episode: how long, how it started, how bad on a 1-10 scale, age group.

They can only ever RAISE the care level (see safety.CONTEXT_RULES): leaving them blank
or entering low values never lowers it. This module only validates and holds the values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from healthtrack.symptoms import SymptomInputError

DURATION_UNITS = ("hours", "days")
AGE_BANDS = ("under 1", "1-17", "18-64", "65+")
# Conditions hidden for an age band because they are very unlikely there (illustrative, not clinical).
# Hiding only removes entries: the other conditions' probabilities are NOT recomputed or reweighted.
AGE_IMPLAUSIBLE: dict[str, frozenset[str]] = {
    "under 1": frozenset({"Type 2 Diabetes", "Hypertension"}),
}
ONSETS = ("sudden", "gradual")
MAX_DAYS = 365
MAX_HOURS = MAX_DAYS * 24
SCORE_RANGE = (1, 10)


@dataclass(frozen=True)
class CaseContext:
    duration_value: int | None = None
    duration_unit: str | None = None
    onset: str | None = None
    severity_score: int | None = None
    age_band: str | None = None

    @property
    def duration_hours(self) -> int | None:
        if self.duration_value is None:
            return None
        return self.duration_value * (24 if self.duration_unit == "days" else 1)

    @property
    def duration_text(self) -> str:
        if self.duration_value is None:
            return ""
        unit = self.duration_unit.rstrip("s") if self.duration_value == 1 else self.duration_unit
        return f"{self.duration_value} {unit}"

    @property
    def is_empty(self) -> bool:
        return (
            self.duration_value is None and self.onset is None
            and self.severity_score is None and self.age_band is None
        )


def _text(value: object, field: str) -> str:
    """Form strings and JSON numbers are accepted; booleans, lists and objects are not."""
    if value is None:
        return ""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise SymptomInputError(f'"{field}" must be text or a whole number.')
    return str(value).strip()


def _whole_number(raw: str, low: int, high: int, message: str) -> int:
    if not re.fullmatch(r"\d{1,5}", raw) or not low <= int(raw) <= high:
        raise SymptomInputError(message)
    return int(raw)


def parse_context(values: Mapping[str, object]) -> CaseContext:
    """Validate the optional fields: duration_value, duration_unit, onset, severity_score.

    Blank means "not given". Anything given must be valid, or SymptomInputError is raised.
    """
    unit = _text(values.get("duration_unit"), "duration_unit").lower()
    raw_value = _text(values.get("duration_value"), "duration_value")
    value = None
    if raw_value:
        unit = unit or "days"
        if unit not in DURATION_UNITS:
            raise SymptomInputError("Choose hours or days for how long you have had the symptoms.")
        value = _whole_number(
            raw_value, 1, MAX_HOURS if unit == "hours" else MAX_DAYS,
            f"How long must be a whole number of {unit}, between 1 and {MAX_HOURS if unit == 'hours' else MAX_DAYS}.",
        )
    else:
        unit = None

    onset = _text(values.get("onset"), "onset").lower() or None
    if onset is not None and onset not in ONSETS:
        raise SymptomInputError("Choose sudden or gradual for how it started.")

    raw_score = _text(values.get("severity_score"), "severity_score")
    score = None
    if raw_score:
        score = _whole_number(raw_score, *SCORE_RANGE, "The severity score must be a whole number from 1 to 10.")

    age_band = _text(values.get("age_band"), "age_band").lower() or None
    if age_band is not None and age_band not in AGE_BANDS:
        raise SymptomInputError("Choose an age group from the list.")
    return CaseContext(value, unit, onset, score, age_band)
