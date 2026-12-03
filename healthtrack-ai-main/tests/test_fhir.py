import copy
import json

import pytest

from healthtrack.fhir import NOTICE_TEXT, to_fhir_bundle, validate_bundle
from healthtrack.ml.model import Prediction
from healthtrack.storage import SavedResult

RESULT = SavedResult(7, "2026-12-01T10:00:00+00:00", ["fever", "chills", "body aches"],
                     [Prediction("Influenza", 0.9), Prediction("COVID-19", 0.06)], "Flu December")


@pytest.fixture
def bundle():
    return to_fhir_bundle(RESULT)


def resources(bundle, kind):
    return [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == kind]


# ---------- shape ----------
def test_bundle_has_one_observation_per_symptom_and_one_condition_per_suggestion(bundle):
    assert bundle["resourceType"] == "Bundle" and bundle["type"] == "collection"
    assert [o["code"]["text"] for o in resources(bundle, "Observation")] == ["fever", "chills", "body aches"]
    assert [c["code"]["text"] for c in resources(bundle, "Condition")] == ["Influenza", "COVID-19"]
    assert bundle["timestamp"] == RESULT.created_at


def test_generated_bundle_conforms_to_the_documented_structure(bundle):
    assert validate_bundle(bundle) == []


def test_every_condition_is_unconfirmed_and_never_a_diagnosis(bundle):
    for condition in resources(bundle, "Condition"):
        [coding] = condition["verificationStatus"]["coding"]
        assert coding["code"] == "unconfirmed"
        assert "not a probability of illness" in condition["note"][0]["text"]
    assert "0.90" in resources(bundle, "Condition")[0]["note"][0]["text"]


def test_observations_are_preliminary_survey_reports(bundle):
    for obs in resources(bundle, "Observation"):
        assert obs["status"] == "preliminary" and obs["valueBoolean"] is True
        assert obs["category"][0]["coding"][0]["code"] == "survey"
        assert obs["effectiveDateTime"] == RESULT.created_at


def test_no_clinical_codes_are_invented_and_no_identity_is_included(bundle):
    text = json.dumps(bundle)
    for invented in ("snomed", "icd", "loinc"):
        assert invented not in text.lower()
    assert '"resourceType": "Patient"' not in text
    assert all("coding" not in r["code"] for r in resources(bundle, "Observation") + resources(bundle, "Condition"))
    assert all(r["subject"] == {"display": "Anonymous (this app stores no patient identity)"}
               for r in resources(bundle, "Observation") + resources(bundle, "Condition"))
    assert "Flu December" not in text  # the episode name is not exported here


def test_bundle_and_every_resource_are_labelled_illustrative(bundle):
    tags = [bundle["meta"]["tag"][0]] + [r["meta"]["tag"][0] for r in resources(bundle, "Observation") + resources(bundle, "Condition")]
    assert all(t["code"] == "illustrative" and t["display"] == NOTICE_TEXT for t in tags)
    assert "not a validated FHIR profile" in NOTICE_TEXT


def test_references_point_at_real_observations_and_ids_are_stable(bundle):
    urls = {e["fullUrl"] for e in bundle["entry"]}
    for condition in resources(bundle, "Condition"):
        for ref in condition["evidence"][0]["detail"]:
            assert ref["reference"] in urls
    assert to_fhir_bundle(RESULT) == bundle  # deterministic, so re-exporting gives the same file
    assert len(urls) == len(bundle["entry"])
    other = SavedResult(8, RESULT.created_at, RESULT.symptoms, RESULT.predictions)
    assert {e["fullUrl"] for e in to_fhir_bundle(other)["entry"]}.isdisjoint(urls)


# ---------- the structure check really checks ----------
def broken(bundle, mutate):
    clone = copy.deepcopy(bundle)
    mutate(clone)
    return validate_bundle(clone)


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda b: b.update(resourceType="Patient"), 'resourceType must be "Bundle"'),
        (lambda b: b.update(type="transaction"), 'type must be "collection"'),
        (lambda b: b.pop("timestamp"), "timestamp must be a string"),
        (lambda b: b.pop("meta"), "illustrative notice tag"),
        (lambda b: b.update(entry=[]), "non-empty list"),
        (lambda b: b["entry"][0].update(fullUrl="http://x"), "urn:uuid"),
        (lambda b: b["entry"][1].update(fullUrl=b["entry"][0]["fullUrl"]), "unique"),
        (lambda b: b["entry"][0]["resource"].update(status="final"), 'status must be "preliminary"'),
        (lambda b: b["entry"][0]["resource"].pop("subject"), "subject is required"),
        (lambda b: b["entry"][0]["resource"].update(valueBoolean=False), "valueBoolean must be true"),
        (lambda b: b["entry"][0]["resource"].update(code={}), "code.text is required"),
        (lambda b: b["entry"][3]["resource"]["verificationStatus"]["coding"][0].update(code="confirmed"), "never confirmed"),
        (lambda b: b["entry"][3]["resource"].update(note=[{"text": "probably this"}]), "not a probability of illness"),
        (lambda b: b["entry"][3]["resource"]["evidence"][0]["detail"].append({"reference": "urn:uuid:nope"}), "matches no Observation"),
        (lambda b: b["entry"][0]["resource"]["meta"].update(tag=[]), "missing the illustrative notice tag"),
        (lambda b: b["entry"][0]["resource"].update(resourceType="Patient"), "resourceType must be one of"),
    ],
)
def test_validation_catches_each_kind_of_problem(bundle, mutate, expected):
    assert any(expected in problem for problem in broken(bundle, mutate)), broken(bundle, mutate)


def test_validation_rejects_non_objects_and_bundles_without_observations(bundle):
    assert validate_bundle("nope") == ["bundle must be an object"]
    only_conditions = {**bundle, "entry": [e for e in bundle["entry"] if e["resource"]["resourceType"] == "Condition"]}
    assert any("references" in p or "matches no Observation" in p or "at least one Observation" in p
               for p in validate_bundle(only_conditions))


# ---------- escaping ----------
EVIL = ['"; DROP TABLE x;--', "</script><img src=x onerror=alert(1)>", '{"resourceType": "Patient"}', "line\nbreak\ttab", "  \u0000"]


def test_hostile_text_stays_data_and_the_file_is_valid_json():
    evil = SavedResult(1, "2026-12-01T10:00:00+00:00", EVIL, [Prediction(EVIL[1], 0.5)], None)
    text = json.dumps(to_fhir_bundle(evil), indent=2)
    parsed = json.loads(text)  # valid JSON: quotes and control characters were escaped
    assert [o["code"]["text"] for o in resources(parsed, "Observation")] == EVIL
    assert resources(parsed, "Condition")[0]["code"]["text"] == EVIL[1]
    assert {e["resource"]["resourceType"] for e in parsed["entry"]} == {"Observation", "Condition"}  # no injected Patient
    assert validate_bundle(parsed) == []
    assert "\n" not in json.dumps(to_fhir_bundle(evil))  # compact form has no raw newline from the data
