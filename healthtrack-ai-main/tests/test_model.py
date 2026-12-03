import json

import numpy as np
import pandas as pd
import pytest

from healthtrack.ml.model import (
    DISPLAY_FLOOR,
    MIN_TOP_CONFIDENCE,
    NoPredictionError,
    SymptomModel,
    UnrecognisedSymptomsError,
)
from healthtrack.ml.training import drop_symptoms, load_dataset


def test_dataset_loads_with_binary_features():
    x, y, symptoms = load_dataset()
    assert x.shape == (len(y), len(symptoms))
    assert set(np.unique(x)) <= {0.0, 1.0}
    assert len(set(y)) >= 10


def test_load_dataset_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv")


def test_load_dataset_rejects_missing_label_column(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"fever": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="condition"):
        load_dataset(path)


def test_load_dataset_rejects_non_binary_values(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"fever": [0, 3], "condition": ["a", "b"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="binary"):
        load_dataset(path)


def test_drop_symptoms_never_empties_a_row():
    x, _, _ = load_dataset()
    degraded = drop_symptoms(x, np.random.default_rng(0), probability=0.95)
    assert degraded.any(axis=1).all()
    assert (degraded <= x).all()  # only removes, never adds


def test_training_writes_metrics_report(trained):
    report = json.loads(trained["metrics_path"].read_text())
    assert report["selected_model"] in report["candidates"]
    best = report["candidates"][report["selected_model"]]["partial_reporting"]
    assert best["top3_accuracy"] > 0.8


def test_model_meets_minimum_accuracy(trained):
    best = trained["report"]["candidates"][trained["report"]["selected_model"]]
    assert best["full_reporting"]["accuracy"] > 0.85


@pytest.mark.parametrize(
    "symptoms, expected",
    [
        (["fever", "body aches", "chills"], "Influenza"),
        (["sneezing", "itchy eyes"], "Allergic Rhinitis"),
        (["painful urination", "frequent urination"], "Urinary Tract Infection"),
        (["wheezing", "shortness of breath"], "Asthma"),
    ],
)
def test_characteristic_symptoms_rank_expected_condition_first(model, symptoms, expected):
    assert model.predict(symptoms)[0].condition == expected


def test_predictions_are_sorted_valid_probabilities(model):
    preds = model.predict(["headache", "nausea"])
    scores = [p.confidence for p in preds]
    assert scores == sorted(scores, reverse=True)
    assert all(DISPLAY_FLOOR <= s <= 1 for s in scores)
    assert sum(scores) <= 1.0 + 1e-9
    assert len(preds) <= 5


def test_top_k_limits_results(model):
    assert len(model.predict(["headache"], top_k=2)) == 2


def test_unknown_symptoms_raise_unrecognised(model):
    with pytest.raises(UnrecognisedSymptomsError):
        model.predict(["toothache", "hiccups"])


def test_empty_symptom_list_raises_unrecognised(model):
    with pytest.raises(UnrecognisedSymptomsError):
        model.predict([])


def test_unknown_terms_are_ignored_when_mixed_with_known(model):
    assert model.predict(["toothache", "fever", "body aches", "chills"])[0].condition == "Influenza"


def test_low_confidence_raises_no_prediction(model):
    # A deliberately flat model: every condition equally likely -> below the threshold.
    class Flat:
        classes_ = np.array(["A", "B", "C", "D", "E", "F", "G", "H"])

        def predict_proba(self, x):
            return np.full((1, 8), 1 / 8)

    flat = SymptomModel(Flat(), ["fever"])
    assert 1 / 8 < MIN_TOP_CONFIDENCE
    with pytest.raises(NoPredictionError):
        flat.predict(["fever"])


def test_model_round_trips_through_disk(model, tmp_path):
    path = tmp_path / "copy.joblib"
    model.save(path)
    reloaded = SymptomModel.load(path)
    assert reloaded.symptoms == model.symptoms
    assert reloaded.predict(["cough", "fever"]) == model.predict(["cough", "fever"])


# ---------- explanations ----------
def test_explain_ranks_contributions_in_descending_order(model):
    pairs = model.explain(["fever", "body aches", "chills", "sore throat"], "Influenza")
    weights = [weight for _, weight in pairs]
    assert weights == sorted(weights, reverse=True)
    assert pairs[0][0] in {"chills", "body aches", "fever"}


def test_explain_only_uses_entered_known_symptoms(model):
    entered = ["fever", "chills", "toothache", "fever"]
    pairs = model.explain(entered, "Influenza")
    symptoms = [s for s, _ in pairs]
    assert sorted(symptoms) == ["chills", "fever"]  # unknown dropped, duplicate collapsed


def test_explain_gives_negative_weight_to_symptoms_that_point_elsewhere(model):
    pairs = dict(model.explain(["sneezing", "itchy eyes"], "Influenza"))
    assert all(weight < 0 for weight in pairs.values())


def test_explain_rejects_unknown_condition(model):
    with pytest.raises(ValueError):
        model.explain(["fever"], "Not A Condition")


def test_explain_returns_empty_for_estimators_without_log_probs():
    class NoLogProbs:
        classes_ = np.array(["A"])

    assert SymptomModel(NoLogProbs(), ["fever"]).explain(["fever"], "A") == []
