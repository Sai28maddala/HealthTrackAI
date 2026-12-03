"""Train, evaluate and persist the symptom -> condition model.

Run from the project root:
    python -m healthtrack.ml.training

Three candidate classifiers are compared on a held-out test split. Because real
users only list the symptoms they *have* (not the ones they lack), the test set
is also evaluated in a "partial reporting" scenario where each symptom is
dropped at random. The winner is picked on that scenario, then refit on all data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB

from healthtrack.ml.calibration import (
    BINS,
    MIN_SYMPTOMS_FOR_UNUSUAL,
    best_fit_scores,
    calibration_scores,
    fit_temperature,
    fit_unusual_threshold,
    reliability_table,
    temper,
)
from healthtrack.ml.evaluation import condition_report
from healthtrack.ml.model import StaleModelError, SymptomModel

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = ROOT / "data" / "symptom_data.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "symptom_model.joblib"
DEFAULT_METRICS_PATH = ROOT / "models" / "metrics.json"

RANDOM_SEED = 42
TEST_SIZE = 0.2
DROP_PROBABILITY = 0.3  # chance a present symptom goes unreported in the partial-reporting test
LABEL_COLUMN = "condition"
CALIBRATION_FOLDS = 5
UNUSUAL_QUANTILE = 0.01  # flag roughly this share of realistic training inputs as "unusual"
RANDOM_COMBINATIONS = 2000  # random symptom sets used to measure how many the guard catches


def candidate_estimators() -> dict[str, object]:
    return {
        "MultinomialNB": MultinomialNB(alpha=1.0),
        "BernoulliNB": BernoulliNB(alpha=1.0),
        "LogisticRegression": LogisticRegression(max_iter=1000, C=1.0),
    }


def load_dataset(path: Path = DEFAULT_DATA_PATH) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load the CSV into (X, y, symptom_names). Raises on malformed data."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run scripts/generate_dataset.py first.")
    frame = pd.read_csv(path)
    if LABEL_COLUMN not in frame.columns:
        raise ValueError(f"Dataset is missing the '{LABEL_COLUMN}' column.")
    symptoms = [c for c in frame.columns if c != LABEL_COLUMN]
    if not symptoms:
        raise ValueError("Dataset has no symptom columns.")
    features = frame[symptoms].to_numpy(dtype=float)
    if not np.isin(features, (0.0, 1.0)).all():
        raise ValueError("Symptom columns must be binary (0/1).")
    return features, frame[LABEL_COLUMN].to_numpy(), symptoms


def drop_symptoms(features: np.ndarray, rng: np.random.Generator, probability: float) -> np.ndarray:
    """Simulate partial reporting: randomly hide present symptoms, keeping at least one per row."""
    degraded = features.copy()
    mask = (rng.random(features.shape) < probability) & (features == 1)
    degraded[mask] = 0
    for i in np.flatnonzero(~degraded.any(axis=1)):  # restore one symptom if a row went empty
        degraded[i, rng.choice(np.flatnonzero(features[i]))] = 1
    return degraded


def _scores(estimator, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    probabilities = estimator.predict_proba(x)
    classes = estimator.classes_
    top1 = classes[probabilities.argmax(axis=1)]
    top3 = classes[np.argsort(probabilities, axis=1)[:, -3:]]
    return {
        "accuracy": round(float(accuracy_score(y, top1)), 4),
        "top3_accuracy": round(float(np.mean([truth in row for truth, row in zip(y, top3)])), 4),
        "log_loss": round(float(log_loss(y, probabilities, labels=classes)), 4),
    }


def out_of_fold_probabilities(make_estimator, x: np.ndarray, y: np.ndarray, degraded: np.ndarray) -> np.ndarray:
    """Probabilities for every training row from models that never saw that row, predicting from the
    `degraded` (partial-reporting) version of it: the situation the app is really used in."""
    from sklearn.model_selection import StratifiedKFold

    folds = StratifiedKFold(CALIBRATION_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    out = None
    for fit_rows, held_rows in folds.split(x, y):
        model = make_estimator().fit(x[fit_rows], y[fit_rows])
        if out is None:
            out = np.zeros((len(y), len(model.classes_)))
        out[held_rows] = model.predict_proba(degraded[held_rows])
    return out


def calibrate_and_guard(
    name: str, fitted, x_train, y_train, x_test, y_test, x_partial
) -> tuple[float, float | None, dict]:
    """Fit temperature scaling and the unusual-combination threshold on the TRAINING split only,
    judge them on the held-out test split, and return (temperature to use, threshold, report)."""
    classes = fitted.classes_
    degraded_train = drop_symptoms(x_train, np.random.default_rng(RANDOM_SEED + 1), DROP_PROBABILITY)
    fitted_t = fit_temperature(
        out_of_fold_probabilities(lambda: candidate_estimators()[name], x_train, y_train, degraded_train), y_train, classes
    )

    scenarios = {"partial_reporting": x_partial, "full_reporting": x_test}
    scores = {
        scenario: {
            "uncalibrated": calibration_scores(fitted.predict_proba(x), y_test, classes),
            "calibrated": calibration_scores(temper(fitted.predict_proba(x), fitted_t), y_test, classes),
        }
        for scenario, x in scenarios.items()
    }
    # Keep whichever has the lower log loss on partial reporting, how the app is used.
    selected = (
        "calibrated"
        if scores["partial_reporting"]["calibrated"]["log_loss"] < scores["partial_reporting"]["uncalibrated"]["log_loss"]
        else "uncalibrated"
    )
    temperature = fitted_t if selected == "calibrated" else 1.0
    probabilities = fitted.predict_proba(x_partial)
    report = {
        "method": "temperature scaling",
        "fitted_on": f"{CALIBRATION_FOLDS}-fold out-of-fold predictions on the training split, symptoms randomly hidden",
        "fitted_temperature": round(fitted_t, 4),
        "temperature_used": round(temperature, 4),
        "selected": selected,
        "selection_rule": "lower log loss on the partial-reporting test split",
        "scores": scores,
        "bins": BINS,
        "reliability": {
            "scenario": "partial_reporting",
            "uncalibrated": reliability_table(probabilities, y_test, classes),
            "calibrated": reliability_table(temper(probabilities, fitted_t), y_test, classes),
        },
        "caveat": "Calibrated to the synthetic data generator, not to real patients.",
    }

    threshold = None
    if hasattr(fitted, "feature_count_"):  # the guard needs Naive Bayes counts
        presence = (fitted.feature_count_ + 1) / (fitted.class_count_[:, None] + 2)
        threshold = fit_unusual_threshold(presence, degraded_train, UNUSUAL_QUANTILE)
        rng = np.random.default_rng(RANDOM_SEED + 2)
        random_sets = np.zeros((RANDOM_COMBINATIONS, x_train.shape[1]))
        for row in random_sets:
            row[rng.choice(x_train.shape[1], size=rng.integers(2, 6), replace=False)] = 1
        report["unusual_combination"] = {
            "score": "best-fitting condition's mean log P(symptom present | condition), for 2+ symptoms",
            "quantile": UNUSUAL_QUANTILE,
            "threshold": round(threshold, 4),
            "min_symptoms": MIN_SYMPTOMS_FOR_UNUSUAL,
            "flagged_realistic_test_inputs": round(float(np.mean(best_fit_scores(presence, x_partial) < threshold)), 4),
            "flagged_random_combinations": round(float(np.mean(best_fit_scores(presence, random_sets) < threshold)), 4),
            "random_combinations_tested": RANDOM_COMBINATIONS,
        }
    return temperature, threshold, report


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict:
    """Compare candidates, refit the best on all data, save model and metrics."""
    features, labels, symptoms = load_dataset(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=labels
    )
    x_partial = drop_symptoms(x_test, np.random.default_rng(RANDOM_SEED), DROP_PROBABILITY)

    results: dict[str, dict] = {}
    fitted: dict[str, object] = {}
    for name, estimator in candidate_estimators().items():
        fitted[name] = estimator.fit(x_train, y_train)
        results[name] = {
            "full_reporting": _scores(estimator, x_test, y_test),
            "partial_reporting": _scores(estimator, x_partial, y_test),
        }

    # Choose on partial reporting (how the app is really used): lowest log loss, i.e. best-calibrated.
    best_name = min(results, key=lambda n: results[n]["partial_reporting"]["log_loss"])
    # Detailed metrics come from the train-split fit, so the test rows stay unseen.
    evaluation = {
        "model": best_name,
        "full_reporting": condition_report(fitted[best_name], x_test, y_test),
        "partial_reporting": condition_report(fitted[best_name], x_partial, y_test),
    }
    temperature, unusual_threshold, calibration = calibrate_and_guard(
        best_name, fitted[best_name], x_train, y_train, x_test, y_test, x_partial
    )
    final = candidate_estimators()[best_name].fit(features, labels)
    version = model_version(data_path, best_name)
    SymptomModel(final, symptoms, temperature, unusual_threshold, version).save(model_path)

    report = {
        "selected_model": best_name,
        "model_version": version,
        "selection_criterion": "lowest log loss under partial symptom reporting",
        "rows": int(len(labels)),
        "symptoms": len(symptoms),
        "conditions": int(len(set(labels))),
        "test_size": TEST_SIZE,
        "drop_probability": DROP_PROBABILITY,
        "seed": RANDOM_SEED,
        "sklearn_version": sklearn.__version__,
        "candidates": results,
        "evaluation": evaluation,
        "calibration": calibration,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def model_version(data_path: Path, model_name: str) -> str:
    """A short, stable id for a trained model: a hash of the dataset bytes, the training settings and the
    scikit-learn version, prefixed with the model type. Same inputs always give the same id."""
    settings = json.dumps(
        [RANDOM_SEED, TEST_SIZE, DROP_PROBABILITY, UNUSUAL_QUANTILE, CALIBRATION_FOLDS, sklearn.__version__],
        sort_keys=True,
    )
    digest = hashlib.sha256(Path(data_path).read_bytes() + settings.encode()).hexdigest()[:10]
    return f"{model_name.lower()}-{digest}"


def ensure_model(model_path: Path = DEFAULT_MODEL_PATH, metrics_path: Path = DEFAULT_METRICS_PATH) -> SymptomModel:
    """Load the saved model, training it first if it does not exist yet."""
    if Path(model_path).exists():
        try:
            return SymptomModel.load(model_path)
        except StaleModelError:
            pass  # saved before calibration existed: retrain below
    train_and_evaluate(model_path=model_path, metrics_path=metrics_path)
    return SymptomModel.load(model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the symptom model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    args = parser.parse_args()

    report = train_and_evaluate(args.data, args.model, args.metrics)
    print(f"{'model':<20}{'scenario':<20}{'acc':>7}{'top3':>7}{'logloss':>9}")
    for name, scenarios in report["candidates"].items():
        for scenario, s in scenarios.items():
            print(f"{name:<20}{scenario:<20}{s['accuracy']:>7}{s['top3_accuracy']:>7}{s['log_loss']:>9}")
    print(f"\nSelected: {report['selected_model']} ({report['selection_criterion']})")
    print(f"Saved model -> {args.model}\nSaved metrics -> {args.metrics}")


if __name__ == "__main__":
    main()
