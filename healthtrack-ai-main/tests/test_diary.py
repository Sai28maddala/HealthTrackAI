import pytest

from healthtrack.diary import MAX_EPISODE_LENGTH, build_timeline, clean_episode
from healthtrack.ml.model import Prediction
from healthtrack.storage import SavedResult
from healthtrack.symptoms import SymptomInputError


def result(id_, when, symptoms, condition="Influenza", confidence=0.8):
    return SavedResult(id_, when, symptoms, [Prediction(condition, confidence)], "Flu")


# ---------- names ----------
@pytest.mark.parametrize("raw, expected", [(None, None), ("", None), ("   ", None), ("  Sore   throat, Dec  ".replace(",", ""), "Sore throat Dec"),
                                           ("Mum's cold - week 1", "Mum's cold - week 1")])
def test_clean_episode_trims_and_collapses(raw, expected):
    assert clean_episode(raw) == expected


@pytest.mark.parametrize("bad", ["<script>alert(1)</script>", "=SUM(A1)", "-rf", "a" * (MAX_EPISODE_LENGTH + 1), "name;drop", "émile"])
def test_clean_episode_rejects_odd_names(bad):
    with pytest.raises(SymptomInputError, match="Episode names"):
        clean_episode(bad)


def test_longest_allowed_name_is_accepted():
    assert clean_episode("a" * MAX_EPISODE_LENGTH) == "a" * MAX_EPISODE_LENGTH


# ---------- timeline ----------
def test_timeline_is_ordered_oldest_first_whatever_the_input_order():
    rows = [
        result(3, "2026-12-03T08:00:00+00:00", ["fever"]),
        result(1, "2026-12-01T08:00:00+00:00", ["cough"]),
        result(2, "2026-12-02T08:00:00+00:00", ["cough", "fever"]),
    ]
    assert [d.date for d in build_timeline(rows).days] == ["2026-12-01", "2026-12-02", "2026-12-03"]


def test_entries_on_one_day_are_merged_and_sorted_by_time():
    rows = [
        result(2, "2026-12-01T18:30:00+00:00", ["fever"]),
        result(1, "2026-12-01T07:05:00+00:00", ["cough"]),
    ]
    [day] = build_timeline(rows).days
    assert [e.time for e in day.entries] == ["07:05", "18:30"]
    assert day.symptoms == ["cough", "fever"]


def test_new_and_dropped_symptoms_are_tracked_day_to_day():
    tl = build_timeline([
        result(1, "2026-12-01T08:00:00+00:00", ["cough", "fever"]),
        result(2, "2026-12-02T08:00:00+00:00", ["fever", "sore throat"]),
        result(3, "2026-12-03T08:00:00+00:00", ["cough"]),
    ])
    d1, d2, d3 = tl.days
    assert d1.new == ["cough", "fever"] and d1.dropped == []
    assert d2.new == ["sore throat"] and d2.dropped == ["cough"]
    assert d3.new == [] and d3.dropped == ["fever", "sore throat"]  # cough returning is not "new"


def test_matrix_has_one_flag_per_day_for_every_symptom():
    tl = build_timeline([
        result(1, "2026-12-01T08:00:00+00:00", ["cough"]),
        result(2, "2026-12-03T08:00:00+00:00", ["cough", "fever"]),
    ])
    assert tl.symptoms == ["cough", "fever"]
    assert tl.matrix == {"cough": [True, True], "fever": [False, True]}
    assert tl.entry_count == 2


def test_empty_input_gives_an_empty_timeline():
    tl = build_timeline([])
    assert tl.days == [] and tl.matrix == {} and tl.entry_count == 0


def test_entry_without_predictions_has_no_top_condition():
    tl = build_timeline([SavedResult(1, "2026-12-01T08:00:00+00:00", ["cough"], [], "x")])
    assert tl.days[0].entries[0].top_condition is None
