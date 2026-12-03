"""Per-condition evaluation of a fitted classifier on a held-out split."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def condition_report(estimator, x: np.ndarray, y: np.ndarray) -> dict:
    """Precision, recall, F1 and support per condition, plus the confusion matrix.

    The matrix rows are the true condition and the columns the predicted one,
    both in the order of `labels`.
    """
    labels = [str(label) for label in estimator.classes_]
    predicted = estimator.predict(x)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=estimator.classes_, zero_division=0
    )
    per_condition = {
        label: {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for label, p, r, f, s in zip(labels, precision, recall, f1, support)
    }
    matrix = confusion_matrix(y, predicted, labels=estimator.classes_)
    return {
        "labels": labels,
        "per_condition": per_condition,
        "macro_f1": round(float(np.mean(f1)), 4),
        "confusion_matrix": matrix.astype(int).tolist(),
    }
