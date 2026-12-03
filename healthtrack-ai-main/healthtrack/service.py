"""Application service: ties input parsing to the model and shapes errors for the UI."""

from __future__ import annotations

from dataclasses import dataclass, field

from healthtrack.context import AGE_IMPLAUSIBLE, CaseContext
from healthtrack.followup import FollowUp, suggest_followups
from healthtrack.ml.model import (
    AgeFilteredError,
    NoPredictionError,
    Prediction,
    PredictionError,
    SymptomModel,
    UnrecognisedSymptomsError,
    UnusualCombinationError,
)
from healthtrack.referrals import URGENCY_ORDER, Referral, base_urgency, parse_severity, raise_urgency, recommend
from healthtrack.safety import Escalation, RedFlagRule, check_context_rules, check_red_flags
from healthtrack.symptoms import SymptomInputError, parse_symptoms

__all__ = ["CheckResult", "SymptomInputError", "run_check"]

MAX_REASONS = 3


@dataclass
class CheckResult:
    known: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    reasons: dict[str, list[str]] = field(default_factory=dict)  # condition -> top supporting symptoms
    followups: list[FollowUp] = field(default_factory=list)  # symptoms worth asking about next
    ruled_out: list[str] = field(default_factory=list)  # symptoms the user answered "no" to
    alerts: list[RedFlagRule] = field(default_factory=list)  # urgent combinations, independent of the model
    severity: str | None = None  # what the user selected (None = not sure)
    context: CaseContext = field(default_factory=CaseContext)  # optional duration, onset, 1-10 score
    escalations: list[Escalation] = field(default_factory=list)  # context rules that applied
    hidden: list[str] = field(default_factory=list)  # conditions left out as very unlikely for the age group
    raised_by: list[Escalation] = field(default_factory=list)  # the ones that lifted the level above its base
    referral: Referral | None = None  # who to see for the top condition, and how soon
    message: str | None = None  # set when no prediction could be made
    reason: str | None = None  # short code for why: unrecognised | low_confidence | unusual_combination | age_filter

    @property
    def ok(self) -> bool:
        return bool(self.predictions)

    @property
    def urgency(self) -> str:
        """Overall care level. A red flag wins even with no prediction; when nothing could be
        assessed we advise seeing a doctor rather than implying all is well."""
        level = rule_level(self.known, self.severity, self.context)
        # When nothing could be suggested the case was not assessed, so it is never self-care.
        return level if self.ok else max(["routine", level], key=URGENCY_ORDER.index)

    @property
    def urgent_messages(self) -> list[str]:
        """What the red banner lists: red-flag rules, plus context rules that reach emergency."""
        extra = [
            f"{e.reason[0].upper()}{e.reason[1:]} needs urgent medical assessment."
            for e in self.escalations if e.level == "emergency"
        ]
        return [alert.message for alert in self.alerts] + extra


_REASONS = {
    AgeFilteredError: "age_filter",
    UnrecognisedSymptomsError: "unrecognised",
    NoPredictionError: "low_confidence",
    UnusualCombinationError: "unusual_combination",
}


def rule_level(symptoms: list[str], severity: str | None, context: CaseContext) -> str:
    """The care level the RULES alone imply: red flags, severity (selected or forced by a severe
    symptom) and the duration/onset/score/age rules. It needs no model and can only rise as symptoms
    or details are added, because every rule is a "these are all present" test and the level is a max."""
    alerts = check_red_flags(symptoms)
    levels = [base_urgency(severity, symptoms, bool(alerts)), *(e.level for e in check_context_rules(symptoms, context))]
    return max(levels, key=URGENCY_ORDER.index)


def top_reasons(model: SymptomModel, symptoms: list[str], condition: str) -> list[str]:
    """The entered symptoms that most support `condition` (positive contributions only)."""
    return [symptom for symptom, weight in model.explain(symptoms, condition) if weight > 0][:MAX_REASONS]


def run_check(
    raw: str | None,
    model: SymptomModel,
    ruled_out: list[str] | None = None,
    severity: str | None = None,
    context: CaseContext | None = None,
) -> CheckResult:
    """Validate input and predict.

    Raises SymptomInputError for invalid input. Model-side failures (nothing
    recognised, low confidence) are returned as a CheckResult with a message,
    so the UI can show a graceful "no prediction" state instead of an error page.
    `ruled_out` holds symptoms the user explicitly said they do not have; they
    lower conditions where that symptom is common. Unmentioned symptoms stay neutral.
    """
    parsed = parse_symptoms(raw, model.vocabulary)
    result = CheckResult(
        known=parsed.known, unknown=parsed.unknown, severity=parse_severity(severity), context=context or CaseContext()
    )
    result.ruled_out = [s for s in (ruled_out or []) if s not in parsed.known]
    result.alerts = check_red_flags(parsed.known)  # before the model, so it applies even if prediction fails
    result.escalations = check_context_rules(parsed.known, result.context)
    try:
        predictions = model.predict(parsed.known, absent=result.ruled_out)
        # Drop conditions that are very unlikely at this age; the rest keep their probabilities unchanged.
        unlikely = AGE_IMPLAUSIBLE.get(result.context.age_band or "", frozenset())
        result.hidden = [p.condition for p in predictions if p.condition in unlikely]
        result.predictions = [p for p in predictions if p.condition not in unlikely]
        if not result.predictions:
            raise AgeFilteredError(
                "None of the conditions this demo knows about fit this age group, so we won't rank any. "
                "Please speak to a healthcare provider."
            )
    except PredictionError as error:
        result.message = str(error)
        result.reason = _REASONS.get(type(error), "no_prediction")
        base = base_urgency(result.severity, parsed.known, bool(result.alerts))
        result.raised_by = _raised_by(result, max(["routine", base], key=URGENCY_ORDER.index))
        return result
    result.reasons = {p.condition: top_reasons(model, parsed.known, p.condition) for p in result.predictions}
    result.followups = suggest_followups(model, result.predictions, parsed.known, result.ruled_out)
    result.referral = recommend(result.predictions[0].condition, parsed.known, result.severity, bool(result.alerts))
    result.raised_by = _raised_by(result, result.referral.urgency)
    for escalation in result.escalations:  # only ever raises; see raise_urgency
        result.referral = raise_urgency(result.referral, escalation.level)
    return result


def _raised_by(result: CheckResult, base: str) -> list[Escalation]:
    """The context rules that lifted the care level above `base` (the level without them)."""
    return [e for e in result.escalations if URGENCY_ORDER.index(e.level) > URGENCY_ORDER.index(base)]
