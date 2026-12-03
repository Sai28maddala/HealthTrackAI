import json

import numpy as np
import pytest

from healthtrack.insights import build_calibration, build_insights, load_metrics, reliability_rows
from healthtrack.ml.calibration import (
    best_fit_score,
    best_fit_scores,
    expected_calibration_error,
    fit_temperature,
    fit_unusual_threshold,
    reliability_table,
    temper,
)
from healthtrack.ml.model import (
    StaleModelError,
    SymptomModel,
    UnusualCombinationError,
)
from healthtrack.ml.training import ensure_model, train_and_evaluate
from healthtrack.service import run_check

CLASSES = np.array(["A", "B"])


# ---------- temperature scaling ----------
def test_temper_one_is_identity_and_rows_still_sum_to_one():
    p = np.array([[0.7, 0.3], [0.2, 0.8]])
    assert temper(p, 1.0) is p
    for t in (0.5, 2.0):
        assert temper(p, t).sum(axis=1) == pytest.approx([1.0, 1.0])


def test_temperature_above_one_softens_below_one_sharpens_and_never_changes_the_ranking():
    p = np.array([0.7, 0.2, 0.1])
    assert temper(p, 2.0)[0] < 0.7 < temper(p, 0.5)[0]
    assert list(np.argsort(temper(p, 3.0))) == list(np.argsort(p))


def test_fit_temperature_recovers_a_known_miscalibration():
    rng = np.random.default_rng(0)
    true_p = rng.dirichlet(np.ones(3), size=4000)
    y = np.array([rng.choice(3, p=row) for row in true_p])
    overconfident = temper(true_p, 0.4)  # pretend the model is too sure
    t = fit_temperature(overconfident, y, np.arange(3))
    assert 2.0 < t < 3.2  # undoing 0.4 needs about 1 / 0.4 = 2.5


def test_fit_temperature_stays_near_one_for_calibrated_probabilities():
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(3), size=4000)
    y = np.array([rng.choice(3, p=row) for row in p])
    assert 0.8 < fit_temperature(p, y, np.arange(3)) < 1.25


# ---------- reliability and ECE ----------
def test_reliability_table_bins_confidence_and_measures_accuracy():
    p = np.array([[0.95, 0.05], [0.92, 0.08], [0.6, 0.4], [0.55, 0.45]])
    y = np.array(["A", "B", "A", "A"])  # the 90-100% bin is right 1 of 2; the 50-60% bin 2 of 2
    rows = {r["low"]: r for r in reliability_table(p, y, CLASSES)}
    assert rows[0.9]["count"] == 2 and rows[0.9]["accuracy"] == 0.5
    assert rows[0.5]["count"] == 2 and rows[0.5]["accuracy"] == 1.0
    assert rows[0.0]["count"] == 0 and rows[0.0]["accuracy"] is None
    assert sum(r["count"] for r in rows.values()) == 4


def test_ece_is_zero_when_confidence_matches_accuracy_and_large_when_it_does_not():
    p = np.tile([0.8, 0.2], (10, 1))
    right_80 = np.array(["A"] * 8 + ["B"] * 2)
    assert expected_calibration_error(p, right_80, CLASSES) == pytest.approx(0.0)
    assert expected_calibration_error(p, np.array(["B"] * 10), CLASSES) == pytest.approx(0.8)


# ---------- what training wrote ----------
@pytest.fixture(scope="module")
def calibration(trained):
    return json.loads(trained["metrics_path"].read_text())["calibration"]


def test_metrics_json_has_calibration_scores_and_a_reliability_table(calibration):
    assert calibration["method"] == "temperature scaling"
    for scenario in ("partial_reporting", "full_reporting"):
        for kind in ("uncalibrated", "calibrated"):
            assert set(calibration["scores"][scenario][kind]) == {"log_loss", "ece"}
            assert 0 <= calibration["scores"][scenario][kind]["ece"] <= 1
    for kind in ("uncalibrated", "calibrated"):
        table = calibration["reliability"][kind]
        assert len(table) == calibration["bins"] == 10
        assert all({"low", "high", "count", "mean_confidence", "accuracy"} <= set(row) for row in table)
    assert "synthetic" in calibration["caveat"]


def test_the_kept_version_is_the_one_with_lower_log_loss(calibration):
    part = calibration["scores"]["partial_reporting"]
    better = "calibrated" if part["calibrated"]["log_loss"] < part["uncalibrated"]["log_loss"] else "uncalibrated"
    assert calibration["selected"] == better
    assert calibration["temperature_used"] == (calibration["fitted_temperature"] if better == "calibrated" else 1.0)


def test_calibration_improves_expected_calibration_error_on_this_data(calibration):
    part = calibration["scores"]["partial_reporting"]
    assert part["calibrated"]["ece"] < part["uncalibrated"]["ece"]


def test_model_uses_the_temperature_and_threshold_that_training_chose(model, calibration):
    assert model.temperature == pytest.approx(calibration["temperature_used"], abs=1e-3)
    assert model.unusual_threshold == pytest.approx(calibration["unusual_combination"]["threshold"], abs=1e-3)


def test_calibration_does_not_change_which_condition_ranks_first(model):
    flat = SymptomModel(model._estimator, model.symptoms)  # same estimator, no calibration
    for symptoms in (["fever", "cough"], ["headache", "nausea"], ["sneezing", "itchy eyes"]):
        calibrated = [p.condition for p in model.predict(symptoms)]
        raw = [p.condition for p in flat.predict(symptoms)]
        shared = min(len(calibrated), len(raw))  # the display cut-off can differ by one entry
        assert calibrated[:shared] == raw[:shared]


# ---------- the unusual-combination guard ----------
def test_unusual_report_is_honest_about_how_coarse_the_guard_is(calibration):
    u = calibration["unusual_combination"]
    assert u["min_symptoms"] == 2 and u["quantile"] == 0.01
    assert u["flagged_realistic_test_inputs"] < 0.05  # rarely blocks realistic input
    assert u["flagged_random_combinations"] > u["flagged_realistic_test_inputs"]  # but catches more of the odd ones


def test_best_fit_score_is_higher_for_a_typical_combination(model):
    presence = model._presence()
    idx = model._index
    typical = best_fit_score(presence, [idx["fever"], idx["body aches"], idx["chills"]])
    odd = best_fit_score(presence, [idx["nosebleed"], idx["itching"], idx["loss of smell"]])
    assert typical > odd and odd < model.unusual_threshold <= typical


def test_threshold_flags_about_the_requested_share_of_training_rows(model):
    rows = np.array([[1 if i in (a, b) else 0 for i in range(len(model.symptoms))] for a in range(10) for b in range(a + 1, 10)])
    th = fit_unusual_threshold(model._presence(), rows, 0.10)
    assert np.mean(best_fit_scores(model._presence(), rows) < th) == pytest.approx(0.10, abs=0.05)


def test_unusual_combination_gets_a_message_instead_of_a_ranking(model):
    with pytest.raises(UnusualCombinationError, match="unusual"):
        model.predict(["nosebleed", "itching", "loss of smell"])
    result = run_check("nosebleed, itching, loss of smell", model)
    assert not result.ok and "unusual" in result.message and result.predictions == []


def test_unusual_check_ignores_a_single_symptom_and_unknown_words(model):
    assert model.predict(["fever"])  # one symptom is never "a combination"
    assert model._check_not_unusual(["nosebleed"]) is None
    assert model._check_not_unusual(["nosebleed", "toothache"]) is None  # unknown words are dropped first, leaving one


def test_unusual_check_is_off_when_the_model_has_no_threshold(model):
    plain = SymptomModel(model._estimator, model.symptoms)
    assert plain.predict(["nosebleed", "itching", "loss of smell"])


def test_red_flags_and_care_level_survive_an_unusual_combination(model):
    # swelling + wheezing is a red flag; if the model also calls it unusual the warning must still show
    result = run_check("swelling, wheezing, nosebleed, itching, loss of smell", model)
    assert result.urgency == "emergency" and result.urgent_messages


def test_unusual_result_never_reads_as_self_care(model):
    result = run_check("nosebleed, itching, loss of smell", model, severity="mild")
    assert result.urgency == "routine"  # "see a doctor", not "self-care"


# ---------- persistence and stale files ----------
def test_temperature_and_threshold_survive_a_save_and_load(model, tmp_path):
    path = tmp_path / "m.joblib"
    model.save(path)
    again = SymptomModel.load(path)
    assert again.temperature == model.temperature and again.unusual_threshold == model.unusual_threshold
    assert again.predict(["fever", "cough"]) == model.predict(["fever", "cough"])


def test_a_model_file_from_before_calibration_is_refused_and_retrained(model, tmp_path):
    import joblib

    path = tmp_path / "old.joblib"
    joblib.dump({"estimator": model._estimator, "symptoms": model.symptoms}, path)  # the old format
    with pytest.raises(StaleModelError):
        SymptomModel.load(path)
    fresh = ensure_model(path, tmp_path / "metrics.json")  # retrains instead of silently running uncalibrated
    assert fresh.temperature != 1.0 or fresh.unusual_threshold is not None


# ---------- the /model page ----------
def test_insights_view_data_for_calibration(trained):
    view = build_calibration(load_metrics(trained["metrics_path"])["calibration"])
    assert view["selected_rows"] and all(0 <= r.said <= 1 and 0 <= r.right <= 1 for r in view["selected_rows"])
    assert sum(r.count for r in view["selected_rows"]) == sum(r.count for r in view["uncalibrated_rows"])
    assert view["unusual"]["threshold"] < 0


def test_reports_from_before_calibration_still_render():
    assert build_calibration(None) is None
    assert build_insights({"selected_model": "X", "selection_criterion": "c", "rows": 1, "symptoms": 1, "conditions": 1,
                           "test_size": .2, "drop_probability": .3, "candidates": {}})["calibration"] is None


def test_reliability_rows_skip_empty_bins_and_compute_the_gap():
    rows = reliability_rows([
        {"low": 0.0, "high": 0.1, "count": 0, "mean_confidence": None, "accuracy": None},
        {"low": 0.9, "high": 1.0, "count": 10, "mean_confidence": 0.95, "accuracy": 0.9},
    ])
    assert len(rows) == 1 and rows[0].label == "90-100%" and rows[0].gap == pytest.approx(-0.05)


def test_training_twice_gives_the_same_calibration(tmp_path):
    a = train_and_evaluate(model_path=tmp_path / "a.joblib", metrics_path=tmp_path / "a.json")["calibration"]
    b = train_and_evaluate(model_path=tmp_path / "b.joblib", metrics_path=tmp_path / "b.json")["calibration"]
    assert a == b
