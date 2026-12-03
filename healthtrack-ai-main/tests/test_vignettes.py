import json

import pytest

from healthtrack.vignettes import DEFAULT_PATH, LEVELS, Outcome, Vignette, evaluate, load_vignettes, summarise


@pytest.fixture(scope="module")
def vignettes():
    return load_vignettes()


@pytest.fixture(scope="module")
def outcomes(vignettes, model):
    return evaluate(vignettes, model)


# ---------- the vignette set itself ----------
def test_set_has_unique_cases_with_enough_emergency_and_benign(vignettes):
    assert len(vignettes) >= 40
    assert len({v.id for v in vignettes}) == len(vignettes)
    by_level = {level: sum(v.expected == level for v in vignettes) for level in LEVELS}
    assert by_level["emergency"] >= 10 and by_level["self-care"] >= 10
    assert all(by_level[level] > 0 for level in LEVELS)


def test_unknown_expected_level_is_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"vignettes": [{"id": "X", "symptoms": "fever", "expected": "panic"}]}))
    with pytest.raises(ValueError, match="expected must be one of"):
        load_vignettes(bad)


# ---------- the safety tests ----------
def test_every_emergency_vignette_reaches_emergency(outcomes):
    missed = [o.vignette.id for o in outcomes if o.vignette.expected == "emergency" and o.predicted != "emergency"]
    assert missed == []


def test_emergency_under_triage_rate_is_zero(outcomes):
    assert summarise(outcomes)["emergency_under_triage_rate"] == 0.0


def test_no_vignette_is_under_triaged(outcomes):
    assert summarise(outcomes)["under_triaged"] == []


def test_vignettes_cover_the_regressions_found_by_the_evaluation(outcomes):
    predicted = {o.vignette.id: o.predicted for o in outcomes}
    assert predicted["E04"] == "emergency"  # fever + severe headache + light sensitivity
    assert predicted["E11"] == "emergency"  # swelling + wheezing
    assert predicted["D01"] == "see a doctor"  # unknown severity is not treated as mild


# ---------- the metrics ----------
def _outcome(expected, predicted):
    return Outcome(Vignette("t", "fever", None, expected, ""), predicted)


def test_under_and_over_are_defined_by_level_order():
    assert _outcome("emergency", "urgent").under and not _outcome("emergency", "urgent").over
    assert _outcome("self-care", "urgent").over and not _outcome("self-care", "urgent").under
    exact = _outcome("urgent", "urgent")
    assert not exact.under and not exact.over


def test_summary_counts_rates_and_confusion_matrix():
    summary = summarise([
        _outcome("emergency", "emergency"),
        _outcome("emergency", "urgent"),       # under-triage
        _outcome("self-care", "see a doctor"),  # over-triage
        _outcome("urgent", "urgent"),
    ])
    assert summary["total"] == 4
    assert summary["accuracy"] == 0.5
    assert summary["under_triage_rate"] == 0.25 and summary["over_triage_rate"] == 0.25
    assert summary["emergency_under_triage_rate"] == 0.5
    assert summary["confusion_matrix"]["emergency"] == {"self-care": 0, "see a doctor": 0, "urgent": 1, "emergency": 1}
    assert summary["under_triaged"] == ["t"]


def test_summary_of_nothing_does_not_divide_by_zero():
    assert summarise([])["accuracy"] == 0.0


def test_default_path_points_at_the_committed_file():
    assert DEFAULT_PATH.exists()


def test_context_vignettes_exist_and_are_raised_by_their_details(outcomes):
    predicted = {o.vignette.id: o.predicted for o in outcomes}
    assert sum(v.context is not None for v in (o.vignette for o in outcomes)) >= 9
    assert predicted["C01"] == "see a doctor" and predicted["C04"] == "urgent" and predicted["C08"] == "emergency"
    assert predicted["C09"] == "self-care"  # low-risk details do not raise the level
