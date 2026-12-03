"""Rule-based red-flag check that runs beside the ML model.

The model ranks conditions by similarity to demo data; it has no notion of
urgency and can be wrong. These rules flag symptom combinations that should
send someone to urgent care whatever the model says. They are illustrative
examples for this demo, not a clinically validated triage protocol.

Rules are data: to add one, append a RedFlagRule. Every symptom must be in the
model vocabulary (a test enforces this, so a typo cannot silently disable a rule).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from healthtrack.context import CaseContext
from healthtrack.referrals import URGENCY_ORDER

URGENT_ADVICE = "Call your local emergency number or go to urgent care now. Do not wait for an appointment."


@dataclass(frozen=True)
class RedFlagRule:
    id: str
    all_of: frozenset[str]  # triggers when every one of these symptoms is entered
    message: str


RED_FLAG_RULES: tuple[RedFlagRule, ...] = (
    RedFlagRule(
        "chest-pain-breathless",
        frozenset({"chest pain", "shortness of breath"}),
        "Chest pain with shortness of breath can be a sign of a heart or lung emergency.",
    ),
    RedFlagRule(
        "fever-severe-headache",
        frozenset({"high fever", "severe headache"}),
        "A high fever with a severe headache can be a sign of a serious infection such as meningitis.",
    ),
    RedFlagRule(
        "swelling-breathless",
        frozenset({"swelling", "shortness of breath"}),
        "Swelling with shortness of breath can be a sign of a severe allergic reaction or heart problem.",
    ),
    RedFlagRule(
        "severe-headache-vision",
        frozenset({"severe headache", "blurred vision"}),
        "A severe headache with blurred vision can be a sign of a stroke or dangerously high blood pressure.",
    ),
    RedFlagRule(
        "high-fever-rash",
        frozenset({"high fever", "rash"}),
        "A high fever with a rash can be a sign of a serious infection that needs prompt assessment.",
    ),
    # Added after the vignette evaluation found these two cases under-triaged (illustrative, not clinical).
    RedFlagRule(
        "fever-severe-headache-light",
        frozenset({"fever", "severe headache", "sensitivity to light"}),
        "Fever with a severe headache and sensitivity to light can be a sign of meningitis.",
    ),
    RedFlagRule(
        "swelling-wheezing",
        frozenset({"swelling", "wheezing"}),
        "Swelling with wheezing can be a sign of a severe allergic reaction.",
    ),
)


def check_red_flags(symptoms: Iterable[str], rules: Iterable[RedFlagRule] = RED_FLAG_RULES) -> list[RedFlagRule]:
    """Return every rule whose symptoms are all present in `symptoms`."""
    entered = set(symptoms)
    return [rule for rule in rules if rule.all_of <= entered]


# ---------- rules that use duration, onset and severity score ----------
# Illustrative, not clinical. These can only RAISE the care level; nothing here can lower it.
RAISABLE_LEVELS = ("routine", "soon", "emergency")  # "watch" is the floor, so a rule never targets it
FEVER = frozenset({"fever", "mild fever", "high fever"})


@dataclass(frozen=True)
class ContextRule:
    id: str
    level: str  # raise the care level to AT LEAST this
    reason: str  # a noun phrase shown to the user; may use {duration} and {score}
    any_of: frozenset[str] = frozenset()  # at least one of these symptoms entered (empty = no condition)
    all_of: frozenset[str] = frozenset()  # all of these entered
    onset: str | None = None
    min_hours: int | None = None
    min_score: int | None = None
    age_band: str | None = None

    def __post_init__(self) -> None:
        if self.level not in RAISABLE_LEVELS:
            raise ValueError(f"{self.id}: level must be one of {RAISABLE_LEVELS}")
        if self.onset is None and self.min_hours is None and self.min_score is None and self.age_band is None:
            raise ValueError(f"{self.id}: a context rule needs an onset, duration, score or age condition")

    def applies(self, symptoms: set[str], context: CaseContext) -> bool:
        if not self.all_of <= symptoms or (self.any_of and not self.any_of & symptoms):
            return False
        if self.onset is not None and context.onset != self.onset:
            return False
        if self.age_band is not None and context.age_band != self.age_band:
            return False
        if self.min_hours is not None and (context.duration_hours or 0) < self.min_hours:
            return False
        if self.min_score is not None and (context.severity_score or 0) < self.min_score:
            return False
        return True


@dataclass(frozen=True)
class Escalation:
    rule_id: str
    level: str
    reason: str


CONTEXT_RULES: tuple[ContextRule, ...] = (
    ContextRule("sudden-severe-headache", "emergency", "a sudden severe headache",
                all_of=frozenset({"severe headache"}), onset="sudden"),
    ContextRule("sudden-chest-or-breath", "emergency", "sudden chest pain or shortness of breath",
                any_of=frozenset({"chest pain", "shortness of breath"}), onset="sudden"),
    ContextRule("score-chest-pain", "emergency", "chest pain rated {score} out of 10",
                all_of=frozenset({"chest pain"}), min_score=9),
    ContextRule("score-breathless", "emergency", "shortness of breath rated {score} out of 10",
                all_of=frozenset({"shortness of breath"}), min_score=9),
    ContextRule("sudden-vision-or-numbness", "soon", "sudden blurred vision or numbness",
                any_of=frozenset({"blurred vision", "numbness in hands or feet"}), onset="sudden"),
    ContextRule("very-severe-score", "soon", "severity rated {score} out of 10", min_score=9),
    ContextRule("high-score", "routine", "severity rated {score} out of 10", min_score=7),
    ContextRule("fever-three-days", "routine", "fever for {duration}", any_of=FEVER, min_hours=72),
    ContextRule("vomiting-diarrhea-two-days", "routine", "vomiting or diarrhea for {duration}",
                any_of=frozenset({"vomiting", "diarrhea"}), min_hours=48),
    ContextRule("lasting-a-week", "routine", "symptoms lasting {duration}", min_hours=24 * 7),
    # Age: only ever raise caution at the extremes of age (illustrative, not clinical).
    ContextRule("infant-any-symptom", "routine", "any symptom in a baby under 1", age_band="under 1"),
    ContextRule("infant-fever", "soon", "fever in a baby under 1", any_of=FEVER, age_band="under 1"),
    ContextRule("infant-vomiting-diarrhea", "soon", "vomiting or diarrhea in a baby under 1",
                any_of=frozenset({"vomiting", "diarrhea"}), age_band="under 1"),
    ContextRule("infant-breathing", "emergency", "breathing difficulty in a baby under 1",
                any_of=frozenset({"shortness of breath", "wheezing"}), age_band="under 1"),
    ContextRule("older-any-symptom", "routine", "any symptom at age 65 or over", age_band="65+"),
    ContextRule("older-chest-or-breath", "emergency", "chest pain or shortness of breath at age 65 or over",
                any_of=frozenset({"chest pain", "shortness of breath"}), age_band="65+"),
)


def check_context_rules(
    symptoms: Iterable[str], context: CaseContext, rules: Iterable[ContextRule] = CONTEXT_RULES
) -> list[Escalation]:
    """Every rule that applies, most urgent first. Empty when no context was given."""
    entered = set(symptoms)
    found = [
        Escalation(rule.id, rule.level, rule.reason.format(duration=context.duration_text, score=context.severity_score))
        for rule in rules
        if rule.applies(entered, context)
    ]
    return sorted(found, key=lambda e: URGENCY_ORDER.index(e.level), reverse=True)
