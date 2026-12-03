"""Shape the training report (models/metrics.json) for the model insights page.

The page cannot use inline styles (CSP), so each confusion-matrix cell gets a
colour level 0-5 that maps to a CSS class.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

COLOUR_LEVELS = 5
LOW_F1 = 0.7  # per-condition F1 below this is highlighted


@dataclass(frozen=True)
class MatrixCell:
    count: int
    level: int  # 0 = empty, 1..COLOUR_LEVELS = share of the row
    correct: bool  # on the diagonal


@dataclass(frozen=True)
class MatrixRow:
    label: str
    cells: list[MatrixCell]
    total: int


@dataclass(frozen=True)
class ConditionRow:
    label: str
    support: int
    precision: float
    recall: float
    f1: float
    f1_partial: float

    @property
    def weak(self) -> bool:
        return self.f1_partial < LOW_F1


def colour_level(count: int, row_total: int) -> int:
    """0 for an empty cell, else 1..COLOUR_LEVELS by the cell's share of its row."""
    if count <= 0 or row_total <= 0:
        return 0
    return min(COLOUR_LEVELS, max(1, math.ceil(count / row_total * COLOUR_LEVELS)))


def matrix_rows(report: dict) -> list[MatrixRow]:
    rows = []
    for i, (label, counts) in enumerate(zip(report["labels"], report["confusion_matrix"])):
        total = sum(counts)
        cells = [MatrixCell(c, colour_level(c, total), i == j) for j, c in enumerate(counts)]
        rows.append(MatrixRow(label, cells, total))
    return rows


def condition_rows(evaluation: dict) -> list[ConditionRow]:
    """One row per condition, weakest (lowest partial-reporting F1) first."""
    full = evaluation["full_reporting"]["per_condition"]
    partial = evaluation["partial_reporting"]["per_condition"]
    rows = [
        ConditionRow(label, m["support"], m["precision"], m["recall"], m["f1"], partial[label]["f1"])
        for label, m in full.items()
    ]
    return sorted(rows, key=lambda row: row.f1_partial)


def load_metrics(path: str | Path) -> dict | None:
    """The saved training report, or None if it is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@dataclass(frozen=True)
class ReliabilityRow:
    label: str  # e.g. "70-80%"
    count: int
    said: float  # mean confidence the model gave
    right: float  # how often its top pick was correct

    @property
    def gap(self) -> float:
        return self.right - self.said


def reliability_rows(table: list[dict]) -> list[ReliabilityRow]:
    """Non-empty confidence bins, lowest confidence first."""
    return [
        ReliabilityRow(f"{round(r['low'] * 100)}-{round(r['high'] * 100)}%", r["count"], r["mean_confidence"], r["accuracy"])
        for r in table if r["count"]
    ]


def build_calibration(calibration: dict | None) -> dict | None:
    """View data for the reliability section; None for reports from before calibration existed."""
    if not calibration:
        return None
    return {
        "report": calibration,
        "selected_rows": reliability_rows(calibration["reliability"][calibration["selected"]]),
        "uncalibrated_rows": reliability_rows(calibration["reliability"]["uncalibrated"]),
        "unusual": calibration.get("unusual_combination"),
    }


def build_insights(metrics: dict | None) -> dict | None:
    """View data for the template; None means "no report yet"."""
    if not metrics:
        return None
    evaluation = metrics.get("evaluation")  # absent in reports from older training runs
    return {
        "selected": metrics["selected_model"],
        "criterion": metrics["selection_criterion"],
        "dataset": {key: metrics[key] for key in ("rows", "symptoms", "conditions", "test_size", "drop_probability")},
        "candidates": metrics["candidates"],
        "conditions": condition_rows(evaluation) if evaluation else [],
        "macro_f1": {
            scenario: evaluation[scenario]["macro_f1"] for scenario in ("full_reporting", "partial_reporting")
        } if evaluation else {},
        "matrices": {
            scenario: matrix_rows(evaluation[scenario]) for scenario in ("partial_reporting", "full_reporting")
        } if evaluation else {},
        "labels": evaluation["full_reporting"]["labels"] if evaluation else [],
        "calibration": build_calibration(metrics.get("calibration")),
    }
