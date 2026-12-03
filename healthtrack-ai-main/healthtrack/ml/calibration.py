"""Probability calibration, reliability measurement and the "unusual combination" guard.

Calibration here is temperature scaling: divide the model's log-probabilities by one
number T and renormalise. T < 1 sharpens, T > 1 softens, and the ranking never changes,
so explanations, follow-up questions and "No" updates keep working unchanged. (sklearn's
CalibratedClassifierCV was considered but wraps the model, which would hide the Naive
Bayes counts those features use.)

Everything is calibrated to the synthetic data generator, not to real patients.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss

BINS = 10
MIN_SYMPTOMS_FOR_UNUSUAL = 2  # a single symptom is not a "combination"
_TEMPERATURE_GRID = np.exp(np.linspace(np.log(0.25), np.log(8.0), 200))


def temper(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Rescale probabilities by `temperature` (1.0 leaves them unchanged). Works on 1-D or 2-D input."""
    if temperature == 1.0:
        return probabilities
    logits = np.log(np.maximum(probabilities, 1e-300)) / temperature
    logits = logits - logits.max(axis=-1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=-1, keepdims=True)


def fit_temperature(probabilities: np.ndarray, y: np.ndarray, classes: np.ndarray) -> float:
    """The T on a fixed grid that minimises log loss for these (held-out) predictions."""
    losses = [log_loss(y, temper(probabilities, t), labels=classes) for t in _TEMPERATURE_GRID]
    return float(_TEMPERATURE_GRID[int(np.argmin(losses))])


def reliability_table(probabilities: np.ndarray, y: np.ndarray, classes: np.ndarray, bins: int = BINS) -> list[dict]:
    """For each confidence bin: how many predictions, their mean top confidence, and how often the top pick was right."""
    confidence = probabilities.max(axis=1)
    correct = classes[probabilities.argmax(axis=1)] == y
    rows = []
    for i in range(bins):
        low, high = i / bins, (i + 1) / bins
        in_bin = (confidence > low) & (confidence <= high) if i else (confidence <= high)
        count = int(in_bin.sum())
        rows.append({
            "low": round(low, 2), "high": round(high, 2), "count": count,
            "mean_confidence": round(float(confidence[in_bin].mean()), 4) if count else None,
            "accuracy": round(float(correct[in_bin].mean()), 4) if count else None,
        })
    return rows


def expected_calibration_error(probabilities: np.ndarray, y: np.ndarray, classes: np.ndarray, bins: int = BINS) -> float:
    """Top-label ECE: the count-weighted average gap between confidence and accuracy across bins."""
    total = len(y)
    return float(sum(
        row["count"] / total * abs(row["accuracy"] - row["mean_confidence"])
        for row in reliability_table(probabilities, y, classes, bins) if row["count"]
    ))


def calibration_scores(probabilities: np.ndarray, y: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    return {
        "log_loss": round(float(log_loss(y, probabilities, labels=classes)), 4),
        "ece": round(expected_calibration_error(probabilities, y, classes), 4),
    }


# ---------- unusual symptom combinations ----------
def best_fit_score(presence: np.ndarray, columns: list[int]) -> float:
    """How well the best-fitting condition explains these symptoms: the highest, over conditions,
    of the mean log P(symptom present | condition). Closer to 0 is more typical.
    `presence` is conditions x symptoms; `columns` are the entered symptoms."""
    return float(np.log(presence[:, columns]).mean(axis=1).max())


def best_fit_scores(presence: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """best_fit_score for each 0/1 row with at least MIN_SYMPTOMS_FOR_UNUSUAL symptoms (others are skipped)."""
    scores = [
        best_fit_score(presence, list(np.flatnonzero(row)))
        for row in rows if row.sum() >= MIN_SYMPTOMS_FOR_UNUSUAL
    ]
    return np.array(scores)


def fit_unusual_threshold(presence: np.ndarray, rows: np.ndarray, quantile: float) -> float:
    """Scores below this are "unusual": the cut-off that flags roughly `quantile` of realistic training inputs."""
    return float(np.quantile(best_fit_scores(presence, rows), quantile))
