"""Adaptive follow-up questions that help separate the leading conditions.

Heuristic: for the top few predicted conditions, a symptom is a good question
when the share of patients who have it differs a lot between them (max minus
min of P(symptom present | condition)). "Yes" adds the symptom; "No" is real
evidence too: the model down-weights conditions where the symptom is common.
This is cheaper to explain than expected information gain and picks the same
kind of symptom: one strongly tied to some leading conditions but not others.

State is kept in the form (hidden fields), never in server memory.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from healthtrack.ml.model import Prediction, PredictionError, SymptomModel
from healthtrack.symptoms import SymptomInputError, normalize, parse_symptoms

MAX_QUESTIONS = 3
CONDITIONS_TO_SEPARATE = 3


@dataclass(frozen=True)
class FollowUp:
    symptom: str
    more_common_in: str  # leading condition where the symptom is most common ...
    more_rate: float
    less_common_in: str  # ... and the one where it is least common
    less_rate: float


@dataclass(frozen=True)
class AnswerEffect:
    """What one Yes/No answer did to the condition that was leading before it."""

    symptom: str
    has_it: bool
    condition: str
    before: float
    after: float | None  # None if the condition is no longer listed
    new_top: str | None  # set when a different condition now leads


def suggest_followups(
    model: SymptomModel,
    predictions: list[Prediction],
    entered: list[str],
    ruled_out: list[str],
    limit: int = MAX_QUESTIONS,
) -> list[FollowUp]:
    """Symptoms not yet entered or ruled out that best separate the top conditions.

    Returns [] when there is only one candidate: there is nothing to separate.
    """
    conditions = [p.condition for p in predictions[:CONDITIONS_TO_SEPARATE]]
    if len(conditions) < 2:
        return []
    presence = model.symptom_presence(conditions)
    if presence is None:
        return []

    spread = presence.max(axis=0) - presence.min(axis=0)
    skip = set(entered) | set(ruled_out)
    candidates = [i for i, symptom in enumerate(model.symptoms) if symptom not in skip and spread[i] > 0]
    candidates.sort(key=lambda i: spread[i], reverse=True)
    return [
        FollowUp(
            symptom=model.symptoms[i],
            more_common_in=conditions[int(presence[:, i].argmax())],
            more_rate=float(presence[:, i].max()),
            less_common_in=conditions[int(presence[:, i].argmin())],
            less_rate=float(presence[:, i].min()),
        )
        for i in candidates[:limit]
    ]


def parse_ruled_out(raw: str | None, vocabulary: frozenset[str]) -> list[str]:
    """Read the hidden ruled-out field, keeping only known symptom names (order kept, no duplicates)."""
    terms = (normalize(term) for term in (raw or "").split(","))
    return list(dict.fromkeys(term for term in terms if term in vocabulary))


def _answer(form: Mapping[str, str], vocabulary: frozenset[str]) -> tuple[str, bool] | None:
    yes = normalize(form.get("answer_yes", ""))
    if yes in vocabulary:
        return yes, True
    no = normalize(form.get("answer_no", ""))
    if no in vocabulary:
        return no, False
    return None


def apply_answer(form: Mapping[str, str], vocabulary: frozenset[str]) -> tuple[str, list[str]]:
    """Fold a Yes/No answer into the submitted symptoms and ruled-out list.

    "Yes" appends the symptom to the symptom text (validated later as usual);
    "No" adds it to the ruled-out list. Answers outside the vocabulary are ignored.
    """
    raw = form.get("symptoms", "")
    ruled_out = parse_ruled_out(form.get("ruled_out"), vocabulary)
    answer = _answer(form, vocabulary)
    if answer is None:
        return raw, ruled_out

    symptom, has_it = answer
    if has_it:
        raw = f"{raw}, {symptom}" if raw.strip() else symptom
        ruled_out = [term for term in ruled_out if term != symptom]
    elif symptom not in ruled_out:
        ruled_out.append(symptom)
    return raw, ruled_out


def describe_answer(form: Mapping[str, str], model: SymptomModel, after: list[Prediction]) -> AnswerEffect | None:
    """Compare the leading condition before and after the answer in `form` (None if there was no answer)."""
    answer = _answer(form, model.vocabulary)
    if answer is None or not after:
        return None
    try:  # recompute the "before" state server-side from the same hidden fields
        known = parse_symptoms(form.get("symptoms"), model.vocabulary).known
        absent = [s for s in parse_ruled_out(form.get("ruled_out"), model.vocabulary) if s not in known]
        before = model.predict(known, absent=absent)
    except (SymptomInputError, PredictionError):
        return None

    top = before[0]
    after_confidence = next((p.confidence for p in after if p.condition == top.condition), None)
    new_top = after[0].condition if after[0].condition != top.condition else None
    return AnswerEffect(answer[0], answer[1], top.condition, top.confidence, after_confidence, new_top)
