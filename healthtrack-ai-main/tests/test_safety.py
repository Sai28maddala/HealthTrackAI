import numpy as np
import pytest

from healthtrack.ml.model import SymptomModel
from healthtrack.safety import RED_FLAG_RULES, RedFlagRule, check_red_flags
from healthtrack.service import run_check


def test_rule_ids_are_unique():
    ids = [rule.id for rule in RED_FLAG_RULES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("rule", RED_FLAG_RULES, ids=lambda r: r.id)
def test_every_rule_symptom_is_in_the_model_vocabulary(model, rule):
    # A misspelt symptom would make the rule impossible to trigger.
    assert rule.all_of <= model.vocabulary


@pytest.mark.parametrize("rule", RED_FLAG_RULES, ids=lambda r: r.id)
def test_every_rule_triggers_on_its_combination(rule):
    assert rule in check_red_flags(sorted(rule.all_of) + ["fatigue"])


@pytest.mark.parametrize("rule", RED_FLAG_RULES, ids=lambda r: r.id)
def test_no_rule_triggers_on_part_of_its_combination(rule):
    for missing in rule.all_of:
        assert rule not in check_red_flags(rule.all_of - {missing})


@pytest.mark.parametrize(
    "symptoms",
    [
        ["sneezing", "itchy eyes", "runny nose"],
        ["fever", "cough", "body aches"],
        ["headache", "nausea", "sensitivity to light"],
        ["chest pain"],
        ["mild fever", "rash", "headache"],
    ],
)
def test_benign_input_triggers_nothing(symptoms):
    assert check_red_flags(symptoms) == []


def test_rules_are_data_and_can_be_swapped():
    custom = (RedFlagRule("demo", frozenset({"a", "b"}), "msg"),)
    assert check_red_flags(["a", "b"], custom) == list(custom)
    assert check_red_flags(["a", "b"]) == []


def test_alert_is_raised_even_when_the_model_declines_to_predict():
    class Flat:  # every condition equally likely -> NoPredictionError
        classes_ = np.array(list("ABCDEFGH"))

        def predict_proba(self, x):
            return np.full((1, 8), 1 / 8)

    flat = SymptomModel(Flat(), ["chest pain", "shortness of breath"])
    result = run_check("chest pain, short of breath", flat)
    assert not result.ok
    assert [alert.id for alert in result.alerts] == ["chest-pain-breathless"]


def test_rules_added_after_the_vignette_evaluation_are_present():
    ids = {rule.id for rule in RED_FLAG_RULES}
    assert {"fever-severe-headache-light", "swelling-wheezing"} <= ids
