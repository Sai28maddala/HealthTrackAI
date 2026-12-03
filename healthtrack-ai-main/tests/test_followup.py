import numpy as np
import pytest

from healthtrack.followup import apply_answer, describe_answer, parse_ruled_out, suggest_followups
from healthtrack.ml.model import Prediction, SymptomModel

FLU_OR_COVID = ["fever", "cough"]  # Influenza ~44% vs COVID-19 ~42%


@pytest.fixture
def flu_or_covid(model):
    return model.predict(FLU_OR_COVID)


def asked(model, predictions, entered, ruled_out=()):
    return [f.symptom for f in suggest_followups(model, predictions, entered, list(ruled_out))]


# ---------- choosing questions ----------
def test_suggestions_exclude_entered_symptoms(model, flu_or_covid):
    suggestions = asked(model, flu_or_covid, FLU_OR_COVID)
    assert 0 < len(suggestions) <= 3
    assert not set(suggestions) & set(FLU_OR_COVID)


def test_suggestions_exclude_ruled_out_symptoms(model, flu_or_covid):
    first = asked(model, flu_or_covid, FLU_OR_COVID)
    again = asked(model, flu_or_covid, FLU_OR_COVID, [first[0]])
    assert first[0] not in again
    assert len(again) == len(first)  # the next-best question takes its place


def test_suggestions_target_symptoms_that_separate_the_leaders(model, flu_or_covid):
    [chills] = [f for f in suggest_followups(model, flu_or_covid, FLU_OR_COVID, []) if f.symptom == "chills"]
    assert chills.more_common_in == "Influenza" and chills.less_common_in == "COVID-19"
    assert chills.more_rate > 0.6 > 0.1 > chills.less_rate


def test_no_questions_when_only_one_candidate(model):
    assert suggest_followups(model, [Prediction("Influenza", 0.96)], ["fever"], []) == []


# ---------- answers change the result ----------
def test_answering_yes_to_a_distinguishing_symptom_raises_top_confidence(model, flu_or_covid):
    assert "chills" in asked(model, flu_or_covid, FLU_OR_COVID)
    after = model.predict(FLU_OR_COVID + ["chills"])[0]
    assert flu_or_covid[0].condition == after.condition == "Influenza"
    assert after.confidence > flu_or_covid[0].confidence + 0.3


def test_answering_no_lowers_conditions_where_the_symptom_is_common(model, flu_or_covid):
    after = {p.condition: p.confidence for p in model.predict(FLU_OR_COVID, absent=["chills"])}
    before = {p.condition: p.confidence for p in flu_or_covid}
    assert after["Influenza"] < before["Influenza"] - 0.2
    assert after["COVID-19"] > before["COVID-19"]
    assert max(after, key=after.get) == "COVID-19"


def test_unmentioned_symptoms_stay_neutral(model, flu_or_covid):
    assert model.predict(FLU_OR_COVID, absent=[]) == flu_or_covid
    assert model.predict(FLU_OR_COVID, absent=["toothache"]) == flu_or_covid  # unknown names are ignored


def test_absent_is_ignored_for_estimators_without_counts():
    class NoCounts:
        classes_ = np.array(["A", "B"])

        def predict_proba(self, x):
            return np.array([[0.7, 0.3]])

    flat = SymptomModel(NoCounts(), ["fever", "chills"])
    assert flat.predict(["fever"], absent=["chills"])[0] == Prediction("A", 0.7)


# ---------- form handling ----------
def test_parse_ruled_out_keeps_only_known_symptoms(model):
    raw = "Chills, toothache, chills, <script>, loss of smell"
    assert parse_ruled_out(raw, model.vocabulary) == ["chills", "loss of smell"]


def test_apply_answer_yes_appends_symptom_and_unrules_it(model):
    form = {"symptoms": "fever, cough", "ruled_out": "chills", "answer_yes": "chills"}
    raw, ruled_out = apply_answer(form, model.vocabulary)
    assert raw == "fever, cough, chills"
    assert ruled_out == []


def test_apply_answer_no_records_ruled_out(model):
    form = {"symptoms": "fever, cough", "ruled_out": "loss of taste", "answer_no": "chills"}
    raw, ruled_out = apply_answer(form, model.vocabulary)
    assert raw == "fever, cough"
    assert ruled_out == ["loss of taste", "chills"]


def test_apply_answer_ignores_values_outside_vocabulary(model):
    form = {"symptoms": "fever", "answer_yes": "=cmd()", "answer_no": "toothache"}
    assert apply_answer(form, model.vocabulary) == ("fever", [])


# ---------- describing what an answer did ----------
def test_describe_answer_no_reports_drop_and_new_leader(model):
    form = {"symptoms": "fever, cough", "answer_no": "chills"}
    after = model.predict(FLU_OR_COVID, absent=["chills"])
    effect = describe_answer(form, model, after)
    assert (effect.symptom, effect.has_it, effect.condition) == ("chills", False, "Influenza")
    assert effect.after < effect.before
    assert effect.new_top == "COVID-19"


def test_describe_answer_yes_reports_rise_without_new_leader(model):
    form = {"symptoms": "fever, cough", "answer_yes": "chills"}
    effect = describe_answer(form, model, model.predict(FLU_OR_COVID + ["chills"]))
    assert effect.has_it and effect.condition == "Influenza"
    assert effect.after > effect.before and effect.new_top is None


def test_describe_answer_is_none_without_an_answer(model, flu_or_covid):
    assert describe_answer({"symptoms": "fever, cough"}, model, flu_or_covid) is None
