"""Symptom diary: validate episode names and turn saved results into a day-by-day timeline.

An episode is just a name on saved results, so ownership, expiry and "delete all my data"
apply to it automatically. Days are UTC dates of the saved time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from healthtrack.storage import SavedResult
from healthtrack.symptoms import SymptomInputError

MAX_EPISODE_LENGTH = 40
_EPISODE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 '.\-]*$")


def clean_episode(raw: str | None) -> str | None:
    """Trim and validate an episode name; blank means "not part of an episode"."""
    name = re.sub(r"\s+", " ", (raw or "").strip())
    if not name:
        return None
    if len(name) > MAX_EPISODE_LENGTH or not _EPISODE_PATTERN.match(name):
        raise SymptomInputError(
            f"Episode names can use letters, numbers, spaces, hyphens, apostrophes and full stops, "
            f"up to {MAX_EPISODE_LENGTH} characters."
        )
    return name


@dataclass(frozen=True)
class Entry:
    id: int
    time: str  # HH:MM (UTC)
    symptoms: list[str]
    top_condition: str | None
    top_confidence: float | None


@dataclass
class Day:
    date: str  # YYYY-MM-DD (UTC)
    entries: list[Entry] = field(default_factory=list)
    symptoms: list[str] = field(default_factory=list)  # union over the day's entries, first-seen order
    new: list[str] = field(default_factory=list)  # not reported on any earlier day
    dropped: list[str] = field(default_factory=list)  # reported the previous day, not today


@dataclass(frozen=True)
class Timeline:
    days: list[Day]
    symptoms: list[str]  # every symptom, in order of first appearance
    matrix: dict[str, list[bool]]  # symptom -> reported on each day (same order as `days`)
    entry_count: int


def build_timeline(results: list[SavedResult]) -> Timeline:
    """Oldest first. Several entries on one day are merged into that day."""
    days: dict[str, Day] = {}
    for result in sorted(results, key=lambda r: (r.created_at, r.id)):
        date, _, rest = result.created_at.partition("T")
        top = result.predictions[0] if result.predictions else None
        day = days.setdefault(date, Day(date))
        day.entries.append(Entry(result.id, rest[:5], result.symptoms, top.condition if top else None,
                                 top.confidence if top else None))
        day.symptoms.extend(s for s in result.symptoms if s not in day.symptoms)

    ordered = list(days.values())
    seen: list[str] = []
    previous: list[str] = []
    for day in ordered:
        day.new = [s for s in day.symptoms if s not in seen]
        day.dropped = [s for s in previous if s not in day.symptoms]
        seen.extend(day.new)
        previous = day.symptoms
    matrix = {s: [s in day.symptoms for day in ordered] for s in seen}
    return Timeline(ordered, seen, matrix, sum(len(d.entries) for d in ordered))
