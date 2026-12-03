import pytest

from healthtrack.app import create_app


@pytest.fixture
def make_client(trained, tmp_path):
    def build(**config):
        app = create_app({
            "TESTING": True,
            "MODEL_PATH": str(trained["model_path"]),
            "METRICS_PATH": str(trained["metrics_path"]),
            "DB_PATH": str(tmp_path / "api.db"),
            **config,
        })
        return app.test_client()

    return build


@pytest.fixture
def api(make_client):
    return make_client()


def predict(client, body, **kwargs):
    return client.post("/api/predict", json=body, **kwargs)


# ---------- 200 ----------
@pytest.mark.parametrize("symptoms", [["fever", "body aches", "chills"], "fever, body aches, chills"])
def test_accepts_a_list_or_a_comma_string(api, symptoms):
    response = predict(api, {"symptoms": symptoms})
    assert response.status_code == 200
    body = response.get_json()
    assert body["predictions"][0]["condition"] == "Influenza"
    assert body["symptoms"]["recognised"] == ["fever", "body aches", "chills"]


def test_success_includes_explanations_follow_ups_and_disclaimer(api):
    body = predict(api, {"symptoms": ["fever", "cough", "toothache"]}).get_json()
    top = body["predictions"][0]
    assert set(top) == {"condition", "confidence", "reasons"}
    assert top["reasons"] and set(top["reasons"]) <= {"fever", "cough"}
    assert "chills" in body["follow_up_questions"]
    assert body["symptoms"]["unrecognised"] == ["toothache"]
    assert body["alerts"] == [] and "urgent_advice" not in body
    assert "Not medical advice" in body["disclaimer"]


def test_red_flags_are_reported_with_urgent_advice(api):
    body = predict(api, {"symptoms": "chest pain, short of breath"}).get_json()
    assert [a["id"] for a in body["alerts"]] == ["chest-pain-breathless"]
    assert "emergency" in body["urgent_advice"]


def test_api_does_not_need_the_form_csrf_token_and_saves_nothing(api):
    assert predict(api, {"symptoms": ["fever"]}).status_code in (200, 422)
    assert "Nothing saved yet" in api.get("/saved").get_data(as_text=True)


# ---------- 400 ----------
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"symptoms": 42},
        {"symptoms": ["fever", 3]},
        {"symptoms": []},
        {"symptoms": ""},
        {"symptoms": ["fever<script>"]},
        ["fever"],
        "fever",
    ],
)
def test_invalid_input_returns_400_with_a_message(api, body):
    response = predict(api, body)
    assert response.status_code == 400
    assert response.get_json()["error"] == "invalid_input"
    assert response.get_json()["message"]


def test_malformed_json_returns_400(api):
    response = api.post("/api/predict", data="{not json", content_type="application/json")
    assert response.status_code == 400


# ---------- 415 / 413 ----------
def test_form_encoded_body_is_rejected_with_415(api):
    response = api.post("/api/predict", data={"symptoms": "fever"})
    assert response.status_code == 415
    assert response.get_json()["error"] == "unsupported_media_type"


def test_oversized_body_returns_json_413(api):
    response = predict(api, {"symptoms": "a" * 20000})
    assert response.status_code == 413
    assert response.get_json()["error"] == "too_large"


# ---------- 422 ----------
def test_no_prediction_returns_422_with_context(api):
    response = predict(api, {"symptoms": ["toothache"]})
    assert response.status_code == 422
    body = response.get_json()
    assert body["error"] == "no_prediction"
    assert body["symptoms"]["unrecognised"] == ["toothache"]
    assert "predictions" not in body


# ---------- 429 ----------
def test_rate_limit_returns_429_with_retry_after(make_client):
    client = make_client(API_RATE_LIMIT=2, API_RATE_WINDOW=60)
    statuses = [predict(client, {"symptoms": ["fever"]}).status_code for _ in range(3)]
    assert 429 not in statuses[:2] and statuses[2] == 429
    blocked = predict(client, {"symptoms": ["fever"]})
    assert blocked.get_json()["error"] == "rate_limited"
    assert 1 <= int(blocked.headers["Retry-After"]) <= 60


def test_rate_limit_is_per_client_ip(make_client):
    client = make_client(API_RATE_LIMIT=1, API_RATE_WINDOW=60)
    assert predict(client, {"symptoms": ["fever"]}).status_code != 429
    assert predict(client, {"symptoms": ["fever"]}).status_code == 429
    other = predict(client, {"symptoms": ["fever"]}, environ_base={"REMOTE_ADDR": "10.0.0.2"})
    assert other.status_code != 429


def test_html_pages_are_not_rate_limited(make_client):
    client = make_client(API_RATE_LIMIT=1, API_RATE_WINDOW=60)
    assert all(client.get("/").status_code == 200 for _ in range(5))


def test_api_returns_a_referral_and_validates_severity(api):
    body = predict(api, {"symptoms": ["sore throat", "painful swallowing", "swollen glands"], "severity": "moderate"}).get_json()
    assert body["referral"]["specialist"] == "ENT specialist"
    assert body["referral"]["urgency"] == "routine"
    assert predict(api, {"symptoms": ["fever"], "severity": "extreme"}).status_code == 400
    assert predict(api, {"symptoms": ["fever"], "severity": 3}).status_code == 400


def test_api_accepts_details_and_explains_what_raised_the_level(api):
    body = predict(api, {"symptoms": ["fever", "cough"], "severity": "mild", "duration_value": 4,
                         "duration_unit": "days"}).get_json()
    assert body["care_level"] == "routine"
    assert body["raised_because"] == ["fever for 4 days"]
    assert body["referral"]["urgency"] == "routine"


def test_api_without_details_has_no_raised_because(api):
    body = predict(api, {"symptoms": ["sneezing", "itchy eyes"], "severity": "mild"}).get_json()
    assert "raised_because" not in body and body["care_level"] == "watch"


@pytest.mark.parametrize("extra", [{"onset": "later"}, {"severity_score": 99}, {"duration_value": -1}, {"severity_score": True}])
def test_api_rejects_invalid_details(api, extra):
    assert predict(api, {"symptoms": ["fever"], **extra}).status_code == 400


def test_api_age_band_raises_care_and_reports_hidden_conditions(api):
    body = predict(api, {"symptoms": "headache, dizziness, fatigue", "severity": "mild", "age_band": "under 1"}).get_json()
    assert body["care_level"] == "routine" and "any symptom in a baby under 1" in body["raised_because"]
    assert "Hypertension" in body["hidden_for_age"]
    assert predict(api, {"symptoms": ["fever"], "age_band": "adult"}).status_code == 400
