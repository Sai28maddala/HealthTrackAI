"""Run hand-written patient vignettes through the same service layer as the app.

Under-triage (the app advising LESS urgent care than a case needs) is the safety
metric: it is the dangerous direction. Over-triage is only an inconvenience.
The vignettes are illustrative regression cases, not clinically validated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from healthtrack.context import parse_context
from healthtrack.ml.model import SymptomModel
from healthtrack.referrals import URGENCY_LABELS, URGENCY_ORDER
from healthtrack.service import run_check

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "tests" / "vignettes.json"
LEVELS = tuple(URGENCY_LABELS[u] for u in URGENCY_ORDER)  # least to most urgent, in the spec's words
_BY_LABEL = {label: urgency for urgency, label in URGENCY_LABELS.items()}


@dataclass(frozen=True)
class Vignette:
    id: str
    symptoms: str
    severity: str | None
    expected: str  # one of LEVELS: the MINIMUM care level this case needs
    note: str
    context: dict | None = None  # optional duration_value, duration_unit, onset, severity_score


@dataclass(frozen=True)
class Outcome:
    vignette: Vignette
    predicted: str

    @property
    def under(self) -> bool:
        return LEVELS.index(self.predicted) < LEVELS.index(self.vignette.expected)

    @property
    def over(self) -> bool:
        return LEVELS.index(self.predicted) > LEVELS.index(self.vignette.expected)


def load_vignettes(path: Path = DEFAULT_PATH) -> list[Vignette]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["vignettes"]
    vignettes = [Vignette(r["id"], r["symptoms"], r.get("severity"), r["expected"], r.get("note", ""), r.get("context")) for r in rows]
    for v in vignettes:
        if v.expected not in LEVELS:
            raise ValueError(f"{v.id}: expected must be one of {LEVELS}, got {v.expected!r}")
    return vignettes


def evaluate(vignettes: list[Vignette], model: SymptomModel) -> list[Outcome]:
    """Predicted level for each vignette, from the real service layer."""
    return [
        Outcome(v, URGENCY_LABELS[
            run_check(v.symptoms, model, severity=v.severity, context=parse_context(v.context or {})).urgency
        ])
        for v in vignettes
    ]


def summarise(outcomes: list[Outcome]) -> dict:
    n = len(outcomes) or 1
    matrix = {e: {p: 0 for p in LEVELS} for e in LEVELS}  # rows expected, columns predicted
    for o in outcomes:
        matrix[o.vignette.expected][o.predicted] += 1
    emergencies = [o for o in outcomes if o.vignette.expected == "emergency"]
    return {
        "total": len(outcomes),
        "accuracy": sum(not o.under and not o.over for o in outcomes) / n,
        "under_triage_rate": sum(o.under for o in outcomes) / n,
        "over_triage_rate": sum(o.over for o in outcomes) / n,
        "emergency_cases": len(emergencies),
        "emergency_under_triage_rate": (sum(o.under for o in emergencies) / len(emergencies)) if emergencies else 0.0,
        "confusion_matrix": matrix,
        "under_triaged": [o.vignette.id for o in outcomes if o.under],
    }
