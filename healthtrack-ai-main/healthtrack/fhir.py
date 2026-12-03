"""An ILLUSTRATIVE, FHIR R4-shaped export of one saved result. It is not a validated FHIR profile.

Documented structure (this is what validate_bundle() checks, and nothing more):

    Bundle (type "collection", tagged "illustrative")
      entry[]  -> { fullUrl: "urn:uuid:...", resource: ... }
        Observation   one per symptom entered
          status "preliminary", category "survey", code.text = symptom name,
          valueBoolean true (the symptom was reported), effectiveDateTime, subject (display only)
        Condition     one per suggested condition
          verificationStatus.coding.code "unconfirmed", code.text = condition name,
          recordedDate, subject (display only), note[] with the model score and a plain statement
          that the score is similarity to synthetic demo data, evidence[].detail -> Observation references

Deliberate gaps: no SNOMED CT / ICD-10 / LOINC codes (the symptom names have no validated mapping,
so everything is plain text), no Patient resource (the app stores no identity), and the conditions
are NEVER presented as diagnoses. Do not use this for real clinical exchange.
"""

from __future__ import annotations

import uuid

from healthtrack.storage import SavedResult

NAMESPACE = uuid.UUID("6f3c2d5e-8a9b-4c1d-9e0f-2b7a4c6d8e10")  # fixed, so the same result gives the same ids
NOTICE_SYSTEM = "urn:healthtrack:notice"
NOTICE_TEXT = "Illustrative FHIR R4-shaped export, not a validated FHIR profile. Not a diagnosis."
ANONYMOUS = {"display": "Anonymous (this app stores no patient identity)"}
SCORE_NOTE = "Model score {score:.2f}: similarity to synthetic demo data, not a probability of illness."
RESOURCE_TYPES = ("Observation", "Condition")


def _notice_tag() -> dict:
    return {"tag": [{"system": NOTICE_SYSTEM, "code": "illustrative", "display": NOTICE_TEXT}]}


def _url(result: SavedResult, kind: str, index: int) -> str:
    return f"urn:uuid:{uuid.uuid5(NAMESPACE, f'{result.id}:{kind}:{index}')}"


def to_fhir_bundle(result: SavedResult) -> dict:
    """The saved result as a FHIR R4-shaped collection Bundle (see the module docstring)."""
    observation_urls = [_url(result, "observation", i) for i in range(len(result.symptoms))]
    entries = []
    for url, symptom in zip(observation_urls, result.symptoms):
        entries.append({"fullUrl": url, "resource": {
            "resourceType": "Observation",
            "id": url.removeprefix("urn:uuid:"),
            "meta": _notice_tag(),
            "status": "preliminary",
            "category": [{"coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "survey"}]}],
            "code": {"text": symptom},
            "subject": ANONYMOUS,
            "effectiveDateTime": result.created_at,
            "valueBoolean": True,
        }})
    for i, prediction in enumerate(result.predictions):
        url = _url(result, "condition", i)
        entries.append({"fullUrl": url, "resource": {
            "resourceType": "Condition",
            "id": url.removeprefix("urn:uuid:"),
            "meta": _notice_tag(),
            "verificationStatus": {"coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
                "code": "unconfirmed", "display": "Unconfirmed"}]},
            "code": {"text": prediction.condition},
            "subject": ANONYMOUS,
            "recordedDate": result.created_at,
            "evidence": [{"detail": [{"reference": obs} for obs in observation_urls]}] if observation_urls else [],
            "note": [{"text": SCORE_NOTE.format(score=prediction.confidence)}],
        }})
    return {
        "resourceType": "Bundle",
        "id": f"healthtrack-{result.id}",
        "meta": _notice_tag(),
        "type": "collection",
        "timestamp": result.created_at,
        "entry": entries,
    }


def validate_bundle(bundle: object) -> list[str]:
    """Check a bundle against the structure documented above. Returns problems; [] means it conforms.

    This checks OUR documented shape only. It is not a FHIR validator."""
    problems: list[str] = []
    if not isinstance(bundle, dict):
        return ["bundle must be an object"]
    if bundle.get("resourceType") != "Bundle":
        problems.append('resourceType must be "Bundle"')
    if bundle.get("type") != "collection":
        problems.append('type must be "collection"')
    if not isinstance(bundle.get("timestamp"), str):
        problems.append("timestamp must be a string")
    if not _has_notice(bundle):
        problems.append("bundle must carry the illustrative notice tag")
    entries = bundle.get("entry")
    if not isinstance(entries, list) or not entries:
        return problems + ["entry must be a non-empty list"]

    urls = [e.get("fullUrl") if isinstance(e, dict) else None for e in entries]
    if any(not (isinstance(u, str) and u.startswith("urn:uuid:")) for u in urls):
        problems.append('every entry needs a fullUrl starting "urn:uuid:"')
    if len(set(urls)) != len(urls):
        problems.append("fullUrl values must be unique")
    observation_urls = {u for u, e in zip(urls, entries) if _type(e) == "Observation"}

    for n, entry in enumerate(entries):
        resource = entry.get("resource") if isinstance(entry, dict) else None
        kind = _type(entry)
        where = f"entry[{n}]"
        if kind not in RESOURCE_TYPES:
            problems.append(f"{where}: resourceType must be one of {RESOURCE_TYPES}")
            continue
        if not _has_notice(resource):
            problems.append(f"{where}: missing the illustrative notice tag")
        if not isinstance(resource.get("subject"), dict):
            problems.append(f"{where}: subject is required")
        if not _text(resource.get("code")):
            problems.append(f"{where}: code.text is required")
        if kind == "Observation":
            if resource.get("status") != "preliminary":
                problems.append(f'{where}: Observation status must be "preliminary"')
            if resource.get("valueBoolean") is not True:
                problems.append(f"{where}: Observation valueBoolean must be true")
            if not isinstance(resource.get("effectiveDateTime"), str):
                problems.append(f"{where}: effectiveDateTime is required")
            if not any(c.get("code") == "survey" for cat in resource.get("category", []) for c in cat.get("coding", [])):
                problems.append(f'{where}: category must include "survey"')
        else:
            codes = [c.get("code") for c in resource.get("verificationStatus", {}).get("coding", [])]
            if codes != ["unconfirmed"]:
                problems.append(f'{where}: a Condition must be "unconfirmed", never confirmed')
            if not isinstance(resource.get("recordedDate"), str):
                problems.append(f"{where}: recordedDate is required")
            if not any("probability of illness" in (note.get("text") or "") for note in resource.get("note", [])):
                problems.append(f"{where}: note must say the score is not a probability of illness")
            for evidence in resource.get("evidence", []):
                for detail in evidence.get("detail", []):
                    if detail.get("reference") not in observation_urls:
                        problems.append(f"{where}: evidence reference {detail.get('reference')!r} matches no Observation")
    if not observation_urls:
        problems.append("at least one Observation is required")
    return problems


def _type(entry: object) -> str | None:
    resource = entry.get("resource") if isinstance(entry, dict) else None
    return resource.get("resourceType") if isinstance(resource, dict) else None


def _text(code: object) -> bool:
    return isinstance(code, dict) and isinstance(code.get("text"), str) and bool(code["text"])


def _has_notice(resource: object) -> bool:
    tags = resource.get("meta", {}).get("tag", []) if isinstance(resource, dict) else []
    return any(isinstance(t, dict) and t.get("system") == NOTICE_SYSTEM and t.get("code") == "illustrative" for t in tags)
