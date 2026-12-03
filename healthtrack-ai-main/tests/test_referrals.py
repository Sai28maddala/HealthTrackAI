import pytest

from healthtrack.referrals import (
    CONDITION_SPECIALISTS,
    ENT,
    GP,
    NEUROLOGIST,
    SEVERE_SYMPTOMS,
    SYMPTOM_SPECIALISTS,
    effective_severity,
    parse_severity,
    recommend,
)
from healthtrack.service import run_check
from healthtrack.symptoms import SymptomInputError


# ---------- data stays in sync with the model ----------
def test_every_condition_has_a_specialist(model):
    assert set(CONDITION_SPECIALISTS) == set(model.conditions)


def test_every_referenced_symptom_is_in_the_vocabulary(model):
    # A misspelt key would silently never match.
    assert set(SYMPTOM_SPECIALISTS) <= model.vocabulary
    assert SEVERE_SYMPTOMS <= model.vocabulary


# ---------- severity ----------
@pytest.mark.parametrize("raw, expected", [(None, None), ("", None), ("  Severe ", "severe"), ("mild", "mild")])
def test_parse_severity_accepts_known_levels(raw, expected):
    assert parse_severity(raw) == expected


@pytest.mark.parametrize("raw", ["extreme", "1", "<script>"])
def test_parse_severity_rejects_anything_else(raw):
    with pytest.raises(SymptomInputError):
        parse_severity(raw)


def test_severe_symptoms_override_the_selection():
    assert effective_severity("mild", ["headache", "high fever"]) == ("severe", ["high fever"])
    assert effective_severity("mild", ["headache"]) == ("mild", [])
    assert effective_severity(None, ["headache"]) == (None, [])


# ---------- recommendation ----------
@pytest.mark.parametrize(
    "severity, urgency, phrase",
    [
        ("severe", "soon", "See a Neurologist soon"),
        ("moderate", "routine", "refer you to a Neurologist"),
        ("mild", "watch", "keep an eye on it"),
        (None, "routine", "refer you to a Neurologist"),  # unknown severity is not treated as mild
    ],
)
def test_urgency_and_advice_follow_severity(severity, urgency, phrase):
    referral = recommend("Migraine", ["headache", "nausea"], severity)
    assert referral.specialist == NEUROLOGIST
    assert referral.urgency == urgency
    assert phrase in referral.advice


def test_red_flag_means_emergency_first():
    referral = recommend("Hypertension", ["chest pain", "shortness of breath"], "mild", urgent=True)
    assert referral.urgency == "emergency"
    assert "urgent care first" in referral.advice


def test_gp_conditions_get_gp_wording():
    referral = recommend("Common Cold", ["runny nose"], "moderate")
    assert referral.specialist == GP
    assert referral.advice == "Book a GP appointment in the next few days."


def test_throat_infection_points_to_ent():
    assert recommend("Strep Throat", ["sore throat"], None).specialist == ENT


def test_symptom_specialists_are_listed_once_and_exclude_the_main_one():
    referral = recommend("Migraine", ["headache", "blurred vision", "rash", "itching", "numbness in hands or feet"], None)
    titles = [doc.title for _, doc in referral.also_relevant]
    assert titles == ["Ophthalmologist", "Dermatologist"]  # neurologist is the main one; dermatologist only once


def test_unknown_condition_falls_back_to_gp():
    assert recommend("Something New", ["fever"], None).specialist == GP


# ---------- through the service ----------
def test_run_check_attaches_a_referral_for_the_top_condition(model):
    result = run_check("headache, nausea, sensitivity to light", model, severity="severe")
    assert result.referral.condition == "Migraine"
    assert result.referral.urgency == "soon"
    assert result.severity == "severe"


def test_run_check_rejects_invalid_severity(model):
    with pytest.raises(SymptomInputError):
        run_check("headache", model, severity="extreme")


def test_no_referral_without_a_prediction(model):
    assert run_check("toothache", model).referral is None


@pytest.mark.parametrize(
    "condition, phrase",
    [("Strep Throat", "an ENT specialist"), ("Food Allergy Reaction", "an Allergist"),
     ("Urinary Tract Infection", "a Urologist"), ("Hypertension", "a Cardiologist")],
)
def test_advice_uses_the_right_article(condition, phrase):
    assert phrase in recommend(condition, [], "severe").advice
