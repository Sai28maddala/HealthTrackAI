"""Inference wrapper around the trained scikit-learn estimator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np

from healthtrack.ml.calibration import MIN_SYMPTOMS_FOR_UNUSUAL, best_fit_score, temper

# Conditions below this probability are not worth showing.
DISPLAY_FLOOR = 0.05
# If even the best condition is below this, we decline to suggest anything.
MIN_TOP_CONFIDENCE = 0.20
DEFAULT_TOP_K = 5


class PredictionError(Exception):
    """Base class for errors the UI can show to the user."""


class UnrecognisedSymptomsError(PredictionError):
    """None of the supplied symptoms exist in the model's vocabulary."""


class NoPredictionError(PredictionError):
    """The model is not confident enough to suggest any condition."""


class UnusualCombinationError(PredictionError):
    """The symptoms together fit none of the known conditions well, so we do not rank anything."""


class AgeFilteredError(PredictionError):
    """Every suggestion was hidden as very unlikely for the age group."""


class StaleModelError(Exception):
    """The saved model file predates calibration and must be retrained."""


@dataclass(frozen=True)
class Prediction:
    condition: str
    confidence: float  # probability in [0, 1]


class SymptomModel:
    """A trained estimator plus the symptom vocabulary it was trained on."""

    def __init__(
        self, estimator, symptoms: list[str], temperature: float = 1.0, unusual_threshold: float | None = None,
        version: str = "unversioned",
    ):
        self._estimator = estimator
        self.version = version  # identifies the data, settings and library the model was trained with
        self.temperature = temperature  # probability calibration, 1.0 = none (see ml/calibration.py)
        self.unusual_threshold = unusual_threshold  # best-fit scores below this are "unusual"; None = check off
        self.symptoms = list(symptoms)
        self._index = {symptom: i for i, symptom in enumerate(self.symptoms)}

    @property
    def vocabulary(self) -> frozenset[str]:
        return frozenset(self._index)

    @property
    def conditions(self) -> list[str]:
        return [str(c) for c in self._estimator.classes_]

    def vectorize(self, symptoms: Iterable[str]) -> np.ndarray:
        """Return a (1, n_symptoms) binary row; unknown symptoms are ignored."""
        row = np.zeros((1, len(self.symptoms)), dtype=float)
        for symptom in symptoms:
            idx = self._index.get(symptom)
            if idx is not None:
                row[0, idx] = 1.0
        return row

    def predict(
        self, symptoms: Iterable[str], top_k: int = DEFAULT_TOP_K, absent: Iterable[str] = ()
    ) -> list[Prediction]:
        """Rank likely conditions with confidence scores.

        `absent` lists symptoms the user explicitly said they do NOT have. Symptoms
        that are simply not mentioned stay neutral.

        Raises:
            UnrecognisedSymptomsError: no supplied symptom is in the vocabulary.
            NoPredictionError: the best candidate is below MIN_TOP_CONFIDENCE.
        """
        symptoms = list(symptoms)
        row = self.vectorize(symptoms)
        if not row.any():
            raise UnrecognisedSymptomsError(
                "None of those symptoms are in our database yet. Try common terms such as fever, cough or headache."
            )

        self._check_not_unusual(symptoms)
        probabilities = temper(self._apply_absent(self._estimator.predict_proba(row)[0], absent), self.temperature)
        ranked = sorted(
            (Prediction(str(c), float(p)) for c, p in zip(self._estimator.classes_, probabilities)),
            key=lambda pred: pred.confidence,
            reverse=True,
        )
        if not ranked or ranked[0].confidence < MIN_TOP_CONFIDENCE:
            raise NoPredictionError(
                "We could not match these symptoms to a condition with enough confidence. "
                "Try adding more symptoms, or speak to a healthcare provider."
            )
        return [p for p in ranked if p.confidence >= DISPLAY_FLOOR][:top_k]

    def _check_not_unusual(self, symptoms: list[str]) -> None:
        """Decline to rank when two or more symptoms together fit no condition well (illustrative guard)."""
        presence = self._presence()
        columns = [self._index[s] for s in dict.fromkeys(symptoms) if s in self._index]
        if self.unusual_threshold is None or presence is None or len(columns) < MIN_SYMPTOMS_FOR_UNUSUAL:
            return
        if best_fit_score(presence, columns) < self.unusual_threshold:
            raise UnusualCombinationError(
                "This combination of symptoms is unusual for the conditions this demo knows about, "
                "so we won't rank any. Please speak to a healthcare provider about all of your symptoms."
            )

    def _presence(self) -> np.ndarray | None:
        """P(symptom present | condition) from the training counts, one row per condition.

        Add-one smoothing keeps a symptom never seen with a condition unlikely
        rather than impossible. None for estimators without per-class counts.
        """
        feature_count = getattr(self._estimator, "feature_count_", None)
        class_count = getattr(self._estimator, "class_count_", None)
        if feature_count is None or class_count is None:
            return None
        return (feature_count + 1) / (class_count[:, None] + 2)

    def symptom_presence(self, conditions: list[str]) -> np.ndarray | None:
        """Rows of P(symptom present | condition) for `conditions` (columns follow self.symptoms)."""
        presence = self._presence()
        if presence is None:
            return None
        return presence[[self.conditions.index(condition) for condition in conditions]]

    def _apply_absent(self, probabilities: np.ndarray, absent: Iterable[str]) -> np.ndarray:
        """Bayes update for explicitly denied symptoms: multiply each condition by
        1 - P(symptom present | condition), then renormalise."""
        columns = [self._index[s] for s in dict.fromkeys(absent) if s in self._index]
        presence = self._presence()
        if not columns or presence is None:
            return probabilities
        log_posterior = np.log(np.maximum(probabilities, 1e-300)) + np.log1p(-presence[:, columns]).sum(axis=1)
        posterior = np.exp(log_posterior - log_posterior.max())
        return posterior / posterior.sum()

    def explain(self, symptoms: Iterable[str], condition: str) -> list[tuple[str, float]]:
        """Rank the entered symptoms by how strongly each one points to `condition`.

        Naive Bayes adds log P(symptom | condition) to a condition's score for every
        entered symptom. The contribution is that term minus the log of the average
        P(symptom | other condition): a log-likelihood ratio where > 0 means the
        symptom favours `condition` over a typical alternative. Unknown symptoms are
        ignored. Returns [] for estimators without per-feature log probabilities.
        """
        log_probs = getattr(self._estimator, "feature_log_prob_", None)
        if log_probs is None:
            return []
        conditions = self.conditions
        if condition not in conditions:
            raise ValueError(f"Unknown condition: {condition}")
        row = conditions.index(condition)
        others = np.delete(np.exp(log_probs), row, axis=0)
        ratios = log_probs[row] - np.log(others.mean(axis=0))

        pairs = [
            (symptom, float(ratios[self._index[symptom]]))
            for symptom in dict.fromkeys(symptoms)  # de-duplicate, keep order
            if symptom in self._index
        ]
        return sorted(pairs, key=lambda pair: pair[1], reverse=True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "estimator": self._estimator, "symptoms": self.symptoms,
            "temperature": self.temperature, "unusual_threshold": self.unusual_threshold,
            "version": self.version,
        }, path)

    @classmethod
    def load(cls, path: Path) -> "SymptomModel":
        payload = joblib.load(path)
        if "temperature" not in payload or "version" not in payload:
            raise StaleModelError(f"{path} was saved by an older version of this app; retrain it.")
        return cls(payload["estimator"], payload["symptoms"], payload["temperature"], payload["unusual_threshold"],
                   payload["version"])
