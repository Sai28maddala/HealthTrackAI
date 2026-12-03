import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("crosscheck", Path(__file__).resolve().parents[1] / "scripts" / "crosscheck_ddxplus.py")
cc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cc)

ROWS = (
    [{"PATHOLOGY": "Influenza", "EVIDENCES": "['E_91', 'E_201', 'E_88', 'E_54_@_V_161']"}] * 6
    + [{"PATHOLOGY": "Influenza", "EVIDENCES": "['E_201']"}] * 4
    + [{"PATHOLOGY": "Ebola", "EVIDENCES": "['E_91']"}] * 50  # not one of the compared pathologies
)


def test_frequencies_count_only_compared_pathologies_and_exact_codes():
    patients, hits = cc.frequencies(ROWS)
    assert patients == {"Influenza": 10}
    assert hits["Influenza"]["fever"] == 6 and hits["Influenza"]["cough"] == 10 and hits["Influenza"]["fatigue"] == 6
    assert "chills" not in hits["Influenza"]


def test_compare_flags_large_gaps_and_skips_unrelated_symptoms():
    patients, hits = cc.frequencies(ROWS)
    profiles = {"Influenza": {"fever": 0.9, "cough": 0.95, "fatigue": 0.2}, "Anemia": {}, "Bronchitis": {}, "Common Cold": {}}
    rows = {r["symptom"]: r for r in cc.compare(profiles, patients, hits)}
    assert rows["fever"]["ddxplus"] == 0.6 and rows["fever"]["flag"]  # 0.9 vs 0.6: a 0.30 gap is at or over the 0.25 threshold
    assert rows["cough"]["ddxplus"] == 1.0 and not rows["cough"]["flag"]  # 0.95 vs 1.0: close
    assert rows["fatigue"]["flag"]  # 0.2 vs 0.6
    assert "chills" not in rows  # neither in my profile nor common in DDXPlus


def test_render_states_it_is_synthetic_and_changes_nothing():
    patients, hits = cc.frequencies(ROWS)
    text = cc.render(cc.compare({"Influenza": {"fever": 0.9}, "Anemia": {}, "Bronchitis": {}, "Common Cold": {}}, patients, hits))
    assert "synthetic" in text and "not real patient data" in text and "Nothing in the app or the model was changed" in text
    assert "(approx.)" not in text  # no Common Cold rows in this sample
