import json

import pytest

from healthtrack.insights import COLOUR_LEVELS, build_insights, colour_level, load_metrics, matrix_rows

SCENARIOS = ("full_reporting", "partial_reporting")


# ---------- metrics schema written by training ----------
@pytest.fixture(scope="module")
def evaluation(trained):
    return json.loads(trained["metrics_path"].read_text())["evaluation"]


def test_evaluation_is_for_the_selected_model(trained, evaluation):
    assert evaluation["model"] == trained["report"]["selected_model"]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_per_condition_metrics_schema(evaluation, scenario):
    report = evaluation[scenario]
    assert len(report["labels"]) == 15
    assert set(report["per_condition"]) == set(report["labels"])
    for metrics in report["per_condition"].values():
        assert set(metrics) == {"precision", "recall", "f1", "support"}
        assert all(0 <= metrics[k] <= 1 for k in ("precision", "recall", "f1"))
        assert metrics["support"] > 0
    assert 0 < report["macro_f1"] <= 1


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_confusion_matrix_is_square_and_rows_match_support(evaluation, scenario):
    report = evaluation[scenario]
    matrix = report["confusion_matrix"]
    assert len(matrix) == len(report["labels"])
    assert all(len(row) == len(report["labels"]) for row in matrix)
    for label, row in zip(report["labels"], matrix):
        assert sum(row) == report["per_condition"][label]["support"]


def test_partial_reporting_is_harder_than_full(evaluation):
    assert evaluation["partial_reporting"]["macro_f1"] < evaluation["full_reporting"]["macro_f1"]


# ---------- view shaping ----------
@pytest.mark.parametrize(
    "count, total, expected",
    [(0, 40, 0), (1, 40, 1), (8, 40, 1), (9, 40, 2), (20, 40, 3), (40, 40, COLOUR_LEVELS), (5, 0, 0)],
)
def test_colour_level_buckets_share_of_row(count, total, expected):
    assert colour_level(count, total) == expected


def test_matrix_rows_mark_the_diagonal_as_correct():
    rows = matrix_rows({"labels": ["A", "B"], "confusion_matrix": [[3, 1], [0, 4]]})
    assert [[c.correct for c in r.cells] for r in rows] == [[True, False], [False, True]]
    assert [r.total for r in rows] == [4, 4]
    assert rows[1].cells[0].level == 0


def test_build_insights_orders_conditions_weakest_first(trained):
    insights = build_insights(load_metrics(trained["metrics_path"]))
    scores = [row.f1_partial for row in insights["conditions"]]
    assert scores == sorted(scores)
    assert len(insights["matrices"]["partial_reporting"]) == 15


def test_build_insights_handles_reports_without_evaluation(trained):
    old = load_metrics(trained["metrics_path"])
    old.pop("evaluation")
    insights = build_insights(old)
    assert insights["selected"] == old["selected_model"]
    assert insights["conditions"] == [] and insights["matrices"] == {}


def test_load_metrics_returns_none_for_missing_or_corrupt_file(tmp_path):
    assert load_metrics(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert load_metrics(bad) is None
    assert build_insights(None) is None
