"""Which kind of doctor to see, and how soon, for the top predicted condition.

Like safety.py this is plain data plus a small function, independent of the ML
model. The mapping and the wording are illustrative for this demo, not a
clinical referral pathway.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from healthtrack.symptoms import SymptomInputError

SEVERITY_LEVELS = ("mild", "moderate", "severe")
URGENCY_ORDER = ("watch", "routine", "soon", "emergency")  # least to most urgent
URGENCY_LABELS = {"watch": "self-care", "routine": "see a doctor", "soon": "urgent", "emergency": "emergency"}
# Entering one of these makes the case "severe" whatever the user selected.
SEVERE_SYMPTOMS = frozenset({"high fever", "severe headache", "chest pain", "shortness of breath"})
MAX_ALSO_RELEVANT = 2


@dataclass(frozen=True)
class Specialist:
    title: str
    focus: str


GP = Specialist("General practitioner (GP)", "your first point of care for common illnesses")
ALLERGIST = Specialist("Allergist", "allergies, hay fever and allergic reactions")
PULMONOLOGIST = Specialist("Pulmonologist", "the lungs and breathing")
ENT = Specialist("ENT specialist", "the ear, nose and throat")
NEUROLOGIST = Specialist("Neurologist", "the brain and nerves, including migraines")
CARDIOLOGIST = Specialist("Cardiologist", "the heart and blood pressure")
UROLOGIST = Specialist("Urologist", "the urinary tract and bladder")
DERMATOLOGIST = Specialist("Dermatologist", "the skin")
OPHTHALMOLOGIST = Specialist("Ophthalmologist", "the eyes and vision")
RHEUMATOLOGIST = Specialist("Rheumatologist", "joints and muscles")

CONDITION_SPECIALISTS: dict[str, Specialist] = {
    "Allergic Rhinitis": ALLERGIST,
    "Anemia": Specialist("Hematologist", "the blood, including anemia"),
    "Asthma": PULMONOLOGIST,
    "Bronchitis": PULMONOLOGIST,
    "COVID-19": GP,
    "Common Cold": GP,
    "Dengue Fever": Specialist("Infectious disease specialist", "infections such as dengue"),
    "Food Allergy Reaction": ALLERGIST,
    "Gastroenteritis": Specialist("Gastroenterologist", "the stomach and intestines"),
    "Hypertension": CARDIOLOGIST,
    "Influenza": GP,
    "Migraine": NEUROLOGIST,
    "Strep Throat": ENT,
    "Type 2 Diabetes": Specialist("Endocrinologist", "hormones and diabetes"),
    "Urinary Tract Infection": UROLOGIST,
}

# Organ-specific symptoms that point to a specialist on their own.
SYMPTOM_SPECIALISTS: dict[str, Specialist] = {
    "blurred vision": OPHTHALMOLOGIST,
    "rash": DERMATOLOGIST,
    "itching": DERMATOLOGIST,
    "joint pain": RHEUMATOLOGIST,
    "chest pain": CARDIOLOGIST,
    "painful urination": UROLOGIST,
    "painful swallowing": ENT,
    "sore throat": ENT,
    "numbness in hands or feet": NEUROLOGIST,
    "wheezing": PULMONOLOGIST,
}


@dataclass(frozen=True)
class Referral:
    condition: str
    specialist: Specialist
    severity: str | None  # effective severity, None if unknown
    severity_from: list[str]  # entered symptoms that made it "severe"
    urgency: str  # "emergency" | "soon" | "routine" | "watch"
    advice: str
    also_relevant: list[tuple[str, Specialist]]  # (symptom, specialist) pairs


def parse_severity(raw: str | None) -> str | None:
    """'' or None means "not sure"; anything else must be a known level."""
    value = (raw or "").strip().lower()
    if not value:
        return None
    if value not in SEVERITY_LEVELS:
        raise SymptomInputError("Choose how bad it feels: mild, moderate or severe.")
    return value


def effective_severity(selected: str | None, symptoms: Iterable[str]) -> tuple[str | None, list[str]]:
    """Severe symptoms override the selection; otherwise the user's choice stands."""
    severe = [s for s in symptoms if s in SEVERE_SYMPTOMS]
    return ("severe", severe) if severe else (selected, [])


def base_urgency(selected_severity: str | None, symptoms: Iterable[str], urgent: bool = False) -> str:
    """How soon, from severity (selected or forced by a severe symptom) and any red flag alone.

    Does not depend on the model, so it still applies when no condition can be suggested.
    """
    if urgent:
        return "emergency"
    severity, _ = effective_severity(selected_severity, symptoms)
    # Only an explicit "mild" earns self-care. Not saying how bad it is must not read as mild
    # (found by the vignette evaluation). Illustrative, not clinical.
    return {"severe": "soon", "moderate": "routine", "mild": "watch"}.get(severity or "", "routine")


def _with_article(title: str) -> str:
    # "an ENT specialist", "an Allergist", but "a Urologist" (starts with a "you" sound).
    return f"{'an' if title[0] in 'AEIO' else 'a'} {title}"


def _advice(specialist: Specialist, urgency: str) -> str:
    who = "a GP" if specialist is GP else _with_article(specialist.title)
    if urgency == "emergency":
        return f"Get urgent care first (see the warning above). Afterwards, {who} can follow up."
    if urgency == "soon":
        if specialist is GP:
            return "See a GP soon, today if you can."
        return f"See {who} soon. If you can't get an appointment quickly, see a GP or an urgent-care clinic today."
    if urgency == "routine":
        if specialist is GP:
            return "Book a GP appointment in the next few days."
        return f"Book a GP appointment in the next few days. They can refer you to {who} if needed."
    if specialist is GP:
        return "Rest and keep an eye on it. See a GP if it lasts more than a few days or gets worse."
    return f"Rest and keep an eye on it. If it lasts more than a few days or gets worse, see a GP, who can refer you to {who}."


def recommend(
    condition: str, symptoms: list[str], selected_severity: str | None, urgent: bool = False
) -> Referral:
    """Who to see for `condition`, and how soon, given severity and any red-flag alert."""
    specialist = CONDITION_SPECIALISTS.get(condition, GP)
    severity, severity_from = effective_severity(selected_severity, symptoms)
    urgency = base_urgency(selected_severity, symptoms, urgent)

    also: list[tuple[str, Specialist]] = []
    for symptom in symptoms:
        other = SYMPTOM_SPECIALISTS.get(symptom)
        if other and other != specialist and other not in (s for _, s in also):
            also.append((symptom, other))
    return Referral(condition, specialist, severity, severity_from, urgency, _advice(specialist, urgency),
                    also[:MAX_ALSO_RELEVANT])


def raise_urgency(referral: Referral, level: str) -> Referral:
    """The same referral at `level` if that is more urgent; never less urgent than it already is."""
    if URGENCY_ORDER.index(level) <= URGENCY_ORDER.index(referral.urgency):
        return referral
    return replace(referral, urgency=level, advice=_advice(referral.specialist, level))
