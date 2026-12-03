import csv
import io

import pytest

from healthtrack.ml.model import Prediction
from healthtrack.saved_results import CSV_COLUMNS, MAX_QUERY_LENGTH, clean_query, csv_safe, filter_results, to_csv, to_records
from healthtrack.storage import SavedResult

FLU = SavedResult(1, "2026-12-01T10:00:00+00:00", ["fever", "chills"],
                  [Prediction("Influenza", 0.9), Prediction("Common Cold", 0.06)])
ALLERGY = SavedResult(2, "2026-12-01T11:00:00+00:00", ["sneezing", "itchy eyes"],
                      [Prediction("Allergic Rhinitis", 0.97)])


# ---------- filtering ----------
@pytest.mark.parametrize(
    "query, expected_ids",
    [("", [1, 2]), ("fever", [1]), ("ALLERGIC", [2]), ("common cold", [1]), ("  itchy   eyes ", [2]), ("toothache", [])],
)
def test_filter_matches_symptoms_and_conditions(query, expected_ids):
    assert [r.id for r in filter_results([FLU, ALLERGY], query)] == expected_ids


def test_clean_query_caps_length():
    assert len(clean_query("a" * 500)) == MAX_QUERY_LENGTH


# ---------- JSON ----------
def test_records_include_ranked_predictions():
    [record] = to_records([FLU])
    assert record["symptoms"] == ["fever", "chills"]
    assert [p["rank"] for p in record["predictions"]] == [1, 2]
    assert record["predictions"][0] == {"rank": 1, "condition": "Influenza", "confidence": 0.9}


# ---------- CSV ----------
def test_csv_has_header_and_one_row_per_prediction():
    rows = list(csv.reader(io.StringIO(to_csv([FLU, ALLERGY]))))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert len(rows) == 1 + 3
    assert rows[1] == ["1", "2026-12-01T10:00:00+00:00", "fever; chills", "1", "Influenza", "0.9000", ""]


@pytest.mark.parametrize("dangerous", ["=1+1", "+cmd", "-2+3", "@SUM(A1)", "\tx", "\rx"])
def test_csv_safe_prefixes_formula_triggers(dangerous):
    assert csv_safe(dangerous) == "'" + dangerous


@pytest.mark.parametrize("value", ["Influenza", "fever; chills", "", 3, 0.5])
def test_csv_safe_leaves_ordinary_values_alone(value):
    assert csv_safe(value) == value


def test_csv_export_neutralises_injected_cells():
    evil = SavedResult(9, "2026-12-01T12:00:00+00:00", ["@SUM(1+1)"],
                       [Prediction('=HYPERLINK("http://evil.example","x")', 0.5)])
    rows = list(csv.reader(io.StringIO(to_csv([evil]))))
    assert rows[1][2] == "'@SUM(1+1)"
    assert rows[1][4].startswith("'=HYPERLINK")
    assert all(not cell.startswith(("=", "+", "-", "@")) for cell in rows[1])


def test_episode_is_exported_and_searchable():
    named = SavedResult(5, "2026-12-02T09:00:00+00:00", ["cough"], [Prediction("Bronchitis", 0.5)], "Winter cough")
    assert to_records([named])[0]["episode"] == "Winter cough"
    assert list(csv.reader(io.StringIO(to_csv([named]))))[1][-1] == "Winter cough"
    assert [r.id for r in filter_results([FLU, named], "winter")] == [5]
