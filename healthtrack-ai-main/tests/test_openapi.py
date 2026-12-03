"""The OpenAPI description must match what the API really does (a contract test)."""

import json
from pathlib import Path

import pytest

from healthtrack.app import create_app

SPEC_PATH = Path(__file__).resolve().parents[1] / "healthtrack" / "openapi.json"
SPEC = json.loads(SPEC_PATH.read_text())


# ---------- a tiny validator for the subset of JSON Schema the spec uses ----------
def resolve(schema):
    while "$ref" in schema:
        node = SPEC
        for part in schema["$ref"].lstrip("#/").split("/"):
            node = node[part]
        schema = node
    return schema


def problems(schema, value, path="$"):
    schema = resolve(schema)
    if value is None and schema.get("nullable"):
        return []
    found = []
    if "oneOf" in schema:
        matching = [s for s in schema["oneOf"] if not problems(s, value, path)]
        return [] if len(matching) == 1 else [f"{path}: matches {len(matching)} of oneOf"]
    kind = schema.get("type")
    checks = {"object": dict, "array": list, "string": str, "boolean": bool, "number": (int, float), "integer": int}
    if kind and (not isinstance(value, checks[kind]) or (kind in ("integer", "number") and isinstance(value, bool))):
        return [f"{path}: expected {kind}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        found.append(f"{path}: {value!r} not in {schema['enum']}")
    if kind in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            found.append(f"{path}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            found.append(f"{path}: above maximum")
    if kind == "array":
        if len(value) < schema.get("minItems", 0):
            found.append(f"{path}: too few items")
        for i, item in enumerate(value):
            found += problems(schema.get("items", {}), item, f"{path}[{i}]")
    if kind == "object":
        for key in schema.get("required", []):
            if key not in value:
                found.append(f"{path}: missing required {key!r}")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                found += problems(sub, value[key], f"{path}.{key}")
    return found


def test_the_validator_itself_catches_mistakes():
    schema = SPEC["components"]["schemas"]["Prediction"]
    assert problems(schema, {"condition": "x", "confidence": 0.5, "reasons": []}) == []
    assert any("missing required" in p for p in problems(schema, {"condition": "x"}))
    assert any("above maximum" in p for p in problems(schema, {"condition": "x", "confidence": 3, "reasons": []}))
    assert any("expected array" in p for p in problems(schema, {"condition": "x", "confidence": 1, "reasons": "no"}))
    assert any("not in" in p for p in problems({"type": "string", "enum": ["a"]}, "b"))


# ---------- the document itself ----------
def test_spec_is_a_well_formed_openapi_3_document():
    assert SPEC["openapi"].startswith("3.") and SPEC["info"]["title"] and "not medical advice" in SPEC["info"]["description"].lower()
    for path, operations in SPEC["paths"].items():
        for method, op in operations.items():
            assert op["operationId"] and op["responses"], (path, method)


def test_every_ref_resolves():
    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                resolve(node)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(SPEC)


# ---------- the contract ----------
@pytest.fixture
def make_client(trained, tmp_path):
    def build(**config):
        app = create_app({"TESTING": True, "MODEL_PATH": str(trained["model_path"]), "METRICS_PATH": str(trained["metrics_path"]),
                          "DB_PATH": str(tmp_path / "oa.db"), "LLM_EXPLAINER": None, **config})
        return app.test_client()
    return build


def body_schema(status):
    return SPEC["paths"]["/api/predict"]["post"]["responses"][str(status)]["content"]["application/json"]["schema"]


def test_documented_examples_return_200_and_the_documented_shape(make_client):
    client = make_client()
    examples = SPEC["paths"]["/api/predict"]["post"]["requestBody"]["content"]["application/json"]["examples"]
    for name, example in examples.items():
        response = client.post("/api/predict", json=example["value"])
        assert response.status_code == 200, name
        assert problems(body_schema(200), response.get_json()) == [], name


def test_every_documented_error_status_is_really_returned_with_the_documented_body(make_client):
    client = make_client()
    cases = {
        400: client.post("/api/predict", json={"symptoms": 5}),
        413: client.post("/api/predict", json={"symptoms": "a" * 20000}),
        415: client.post("/api/predict", data={"symptoms": "fever"}),
        422: client.post("/api/predict", json={"symptoms": ["toothache"]}),
    }
    for status, response in cases.items():
        assert response.status_code == status
        assert problems(body_schema(status), response.get_json()) == [], status


def test_429_has_the_documented_body_and_retry_after_header(make_client):
    client = make_client(API_RATE_LIMIT=1, API_RATE_WINDOW=60)
    client.post("/api/predict", json={"symptoms": ["fever"]})
    response = client.post("/api/predict", json={"symptoms": ["fever"]})
    assert response.status_code == 429 and problems(body_schema(429), response.get_json()) == []
    assert int(response.headers["Retry-After"]) >= 1


def test_documented_statuses_are_exactly_the_ones_the_api_can_return():
    assert set(SPEC["paths"]["/api/predict"]["post"]["responses"]) == {"200", "400", "413", "415", "422", "429"}


def test_every_documented_request_field_is_accepted(make_client):
    client = make_client(API_RATE_LIMIT=1000)
    properties = SPEC["components"]["schemas"]["PredictRequest"]["properties"]
    samples = {"severity": "moderate", "duration_value": 3, "duration_unit": "days", "onset": "gradual",
               "severity_score": 4, "age_band": "18-64"}
    assert set(samples) | {"symptoms"} == set(properties)
    for field, value in samples.items():
        assert client.post("/api/predict", json={"symptoms": ["fever", "cough"], field: value}).status_code == 200, field
        assert problems(properties[field], value) == [], field  # the sample is valid under the documented schema too


def test_responses_never_contain_undocumented_fields(make_client):
    client = make_client(API_RATE_LIMIT=1000)
    documented_ok = set(SPEC["components"]["schemas"]["PredictResponse"]["properties"])
    documented_422 = set(SPEC["components"]["schemas"]["NoPrediction"]["properties"])
    seen = set()
    for payload in (
        {"symptoms": "fever, cough"},
        {"symptoms": "chest pain, shortness of breath"},
        {"symptoms": "fever, cough", "severity": "mild", "duration_value": 4, "duration_unit": "days"},
        {"symptoms": "headache, dizziness, fatigue", "age_band": "under 1"},
    ):
        body = client.post("/api/predict", json=payload).get_json()
        assert set(body) <= documented_ok, set(body) - documented_ok
        assert problems(body_schema(200), body) == []
        seen |= set(body)
    assert {"urgent_advice", "raised_because", "hidden_for_age"} <= seen  # the optional fields were exercised
    unusual = client.post("/api/predict", json={"symptoms": ["nosebleed", "itching", "loss of smell"]}).get_json()
    assert set(unusual) <= documented_422 and problems(body_schema(422), unusual) == []


def test_healthz_matches_its_schema(make_client):
    body = make_client().get("/healthz").get_json()
    assert problems(SPEC["paths"]["/healthz"]["get"]["responses"]["200"]["content"]["application/json"]["schema"], body) == []


def test_the_spec_is_served_by_the_api(make_client):
    response = make_client().get("/api/openapi.json")
    assert response.status_code == 200 and response.mimetype == "application/json"
    assert response.get_json() == SPEC


# ---------- the generated documents are up to date ----------
def test_datasheet_and_model_card_match_the_data_and_metrics():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "build_docs.py"
    spec = importlib.util.spec_from_file_location("build_docs", path)
    build_docs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_docs)
    for doc, text in build_docs.build().items():
        assert doc.read_text(encoding="utf-8") == text, f"{doc.name} is out of date: run python scripts/build_docs.py"
