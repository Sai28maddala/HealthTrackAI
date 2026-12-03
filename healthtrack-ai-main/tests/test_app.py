import re
from datetime import datetime, timedelta, timezone

import pytest

from healthtrack.app import create_app

TOKEN = "test-token"


@pytest.fixture
def client(trained, tmp_path):
    app = create_app({
        "TESTING": True,
        "MODEL_PATH": str(trained["model_path"]),
        "METRICS_PATH": str(trained["metrics_path"]),
        "DB_PATH": str(tmp_path / "app.db"),
    })
    with app.test_client() as c:
        with c.session_transaction() as session:
            session["csrf"] = TOKEN
        yield c


def post(client, url, **data):
    return client.post(url, data={"csrf_token": TOKEN, **data})


# ---------- form + validation ----------
def test_home_page_renders_form(client):
    html = client.get("/").get_data(as_text=True)
    assert 'name="symptoms"' in html
    assert 'name="csrf_token"' in html


def test_home_page_shows_model_stats_and_symptom_limit(client):
    html = client.get("/").get_data(as_text=True)
    assert "<strong>50</strong> symptoms tracked" in html
    assert "<strong>15</strong> conditions mapped" in html
    assert 'data-max="15"' in html


def test_results_page_marks_top_match_and_lists_entered_symptoms(client):
    html = post(client, "/check", symptoms="fever, body aches, chills").get_data(as_text=True)
    assert "Top match" in html
    assert html.count('class="prediction-card tier-high"') >= 1
    assert "<li>fever</li>" in html


@pytest.mark.parametrize("raw", ["", "   ", ",,,"])
def test_empty_symptoms_show_validation_error(client, raw):
    response = post(client, "/check", symptoms=raw)
    assert response.status_code == 400
    assert "Enter at least one symptom" in response.get_data(as_text=True)


def test_invalid_characters_show_validation_error_and_keep_input(client):
    response = post(client, "/check", symptoms="fever<script>alert(1)</script>")
    html = response.get_data(as_text=True)
    assert response.status_code == 400
    assert "not a valid symptom" in html
    assert "<script>alert(1)" not in html  # escaped by Jinja


# ---------- predictions ----------
def test_valid_symptoms_show_ranked_conditions_with_confidence(client):
    response = post(client, "/check", symptoms="fever, body aches, chills")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "Influenza" in html
    assert "%" in html
    assert "Save result" in html


def test_synonyms_work_end_to_end(client):
    html = post(client, "/check", symptoms="tummy ache, throwing up, loose stools").get_data(as_text=True)
    assert "Gastroenteritis" in html


def test_unrecognised_symptoms_degrade_gracefully(client):
    response = post(client, "/check", symptoms="toothache")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "couldn&#39;t suggest" in html or "couldn't suggest" in html
    assert "toothache" in html
    assert "Save result" not in html


def test_partially_recognised_input_notes_what_was_ignored(client):
    html = post(client, "/check", symptoms="fever, toothache, chills, body aches").get_data(as_text=True)
    assert "didn&#39;t recognise: toothache" in html or "didn't recognise: toothache" in html
    assert "Influenza" in html


# ---------- save / list / delete ----------
def test_save_list_and_delete_flow(client):
    assert "Nothing saved yet" in client.get("/saved").get_data(as_text=True)

    response = client.post("/save", data={"csrf_token": TOKEN, "symptoms": "sneezing, itchy eyes"}, follow_redirects=True)
    html = response.get_data(as_text=True)
    assert "Result saved" in html
    assert "Allergic Rhinitis" in html

    delete_url = [part for part in html.split('"') if part.startswith("/saved/") and part.endswith("/delete")][0]
    after = client.post(delete_url, data={"csrf_token": TOKEN}, follow_redirects=True).get_data(as_text=True)
    assert "Saved result deleted" in after
    assert "Nothing saved yet" in after


def test_save_ignores_client_supplied_scores(client):
    # Extra fields are ignored: predictions are always recomputed server-side.
    client.post("/save", data={"csrf_token": TOKEN, "symptoms": "fever, body aches, chills", "confidence": "0.01"})
    html = client.get("/saved").get_data(as_text=True)
    # The stored score is the model's (~96%), not the forged 0.01 the client sent.
    assert re.search(r'Influenza <span class="score">9\d%', html)
    assert 'class="score">1%' not in html


def test_save_without_symptoms_is_rejected(client):
    html = client.post("/save", data={"csrf_token": TOKEN, "symptoms": ""}, follow_redirects=True).get_data(as_text=True)
    assert "Enter at least one symptom" in html
    assert "Nothing saved yet" in client.get("/saved").get_data(as_text=True)


def test_save_with_unrecognised_symptoms_saves_nothing(client):
    html = client.post("/save", data={"csrf_token": TOKEN, "symptoms": "toothache"}, follow_redirects=True).get_data(as_text=True)
    assert "nothing to save" in html


def test_delete_unknown_id_returns_404(client):
    assert client.post("/saved/9999/delete", data={"csrf_token": TOKEN}).status_code == 404


# ---------- security ----------
@pytest.mark.parametrize("url", ["/check", "/save", "/saved/1/delete"])
def test_post_without_csrf_token_is_rejected(client, url):
    assert client.post(url, data={"symptoms": "fever"}).status_code == 400


def test_post_with_wrong_csrf_token_is_rejected(client):
    assert client.post("/check", data={"csrf_token": "wrong", "symptoms": "fever"}).status_code == 400


def test_security_headers_are_set(client):
    headers = client.get("/").headers
    assert "default-src 'self'" in headers["Content-Security-Policy"]
    assert headers["X-Content-Type-Options"] == "nosniff"


def test_oversized_request_is_rejected(client):
    response = client.post("/check", data={"csrf_token": TOKEN, "symptoms": "a" * 20000})
    assert response.status_code == 413


def test_secret_key_is_not_hard_coded(trained, tmp_path, monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    cfg = {"MODEL_PATH": str(trained["model_path"]), "DB_PATH": str(tmp_path / "a.db")}
    assert create_app(cfg).config["SECRET_KEY"] != create_app(cfg).config["SECRET_KEY"]


# ---------- misc ----------
def test_health_endpoint(client):
    assert client.get("/healthz").get_json()["status"] == "ok"


def test_unknown_route_renders_friendly_404(client):
    response = client.get("/missing")
    assert response.status_code == 404
    assert "Page not found" in response.get_data(as_text=True)


def test_results_page_explains_each_condition(client):
    html = post(client, "/check", symptoms="fever, body aches, chills").get_data(as_text=True)
    assert "Mostly because of:" in html
    assert re.search(r"Mostly because of: <strong>[a-z ,]*chills", html)


# ---------- follow-up questions ----------
def test_results_page_offers_follow_up_questions(client):
    html = post(client, "/check", symptoms="fever, cough").get_data(as_text=True)
    assert "Help narrow it down" in html
    assert 'name="answer_yes" value="chills"' in html


def test_answering_yes_reruns_prediction_with_symptom_added(client):
    html = post(client, "/check", symptoms="fever, cough", answer_yes="chills").get_data(as_text=True)
    assert "Based on: fever, cough, chills" in html
    assert re.search(r"Influenza</span>\s*<span class=\"score\">9\d%", html)


def test_answering_no_rules_symptom_out_and_stops_asking(client):
    html = post(client, "/check", symptoms="fever, cough", answer_no="chills").get_data(as_text=True)
    assert "Not present: chills" in html
    assert 'name="answer_yes" value="chills"' not in html
    assert 'name="ruled_out" value="chills"' in html


def test_answering_no_changes_the_ranking_and_says_so(client):
    html = post(client, "/check", symptoms="fever, cough", answer_no="chills").get_data(as_text=True)
    assert "You said you don&#39;t have <strong>chills</strong>" in html or "don't have <strong>chills</strong>" in html
    assert "<strong>COVID-19</strong> is now the top match" in html
    assert re.search(r'Top match</span>COVID-19', html)


def test_follow_up_questions_explain_why_they_are_asked(client):
    html = post(client, "/check", symptoms="fever, cough").get_data(as_text=True)
    assert re.search(r"Common in Influenza \(\d+% of cases\), less so in COVID-19", html)


def test_single_remaining_match_says_nothing_is_left_to_narrow(client):
    html = post(client, "/check", symptoms="fever, cough", answer_yes="chills").get_data(as_text=True)
    assert "nothing left to narrow down" in html
    assert "You said you have <strong>chills</strong>" in html


# ---------- red-flag safety layer ----------
def test_urgent_banner_appears_above_results_for_red_flag_combination(client):
    html = post(client, "/check", symptoms="chest pain, short of breath").get_data(as_text=True)
    assert 'class="urgent" role="alert"' in html
    assert "Get urgent medical help" in html
    assert html.index("Get urgent medical help") < html.index('class="predictions"')


def test_no_urgent_banner_for_benign_symptoms(client):
    html = post(client, "/check", symptoms="sneezing, itchy eyes").get_data(as_text=True)
    assert 'class="urgent"' not in html


# ---------- model insights page ----------
def test_model_page_shows_comparison_metrics_and_confusion_matrix(client, trained):
    response = client.get("/model")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert trained["report"]["selected_model"] in html
    assert "Candidate models" in html
    assert "F1, partial reporting" in html
    assert "Confusion matrix, partial reporting" in html
    assert 'class="cm-5 cm-correct"' in html
    assert "Intended use and limitations" in html
    assert "style=" not in html  # CSP forbids inline styles


def test_model_page_without_report_explains_how_to_create_one(trained, tmp_path):
    app = create_app({
        "TESTING": True,
        "MODEL_PATH": str(trained["model_path"]),
        "METRICS_PATH": str(tmp_path / "missing.json"),
        "DB_PATH": str(tmp_path / "app.db"),
    })
    response = app.test_client().get("/model")
    assert response.status_code == 200
    assert "No training report found" in response.get_data(as_text=True)


# ---------- saved results: detail, filter, export ----------
def save(client, symptoms):
    client.post("/save", data={"csrf_token": TOKEN, "symptoms": symptoms})


def test_saved_detail_shows_symptoms_full_ranking_and_timestamp(client):
    save(client, "headache")  # several conditions, so more than the 3 shown on the list
    html = client.get("/saved").get_data(as_text=True)
    detail_url = re.search(r'href="(/saved/\d+)"', html).group(1)
    detail = client.get(detail_url).get_data(as_text=True)
    assert "Saved result" in detail
    assert "<time datetime=" in detail
    assert "<li>headache</li>" in detail
    assert detail.count('class="prediction-card') == 5


def test_saved_detail_unknown_id_returns_404(client):
    assert client.get("/saved/9999").status_code == 404


def test_saved_list_filters_server_side_without_js(client):
    save(client, "fever, body aches, chills")
    save(client, "sneezing, itchy eyes")
    html = client.get("/saved?q=sneezing").get_data(as_text=True)
    assert "Allergic Rhinitis" in html and "Influenza" not in html
    assert "1 of 2 saved" in html
    assert "No saved results match" in client.get("/saved?q=toothache").get_data(as_text=True)


def test_export_json_downloads_all_saved_results(client):
    save(client, "fever, body aches, chills")
    response = client.get("/saved/export.json")
    assert response.mimetype == "application/json"
    assert "attachment" in response.headers["Content-Disposition"]
    [record] = response.get_json()["saved_results"]
    assert record["symptoms"] == ["fever", "body aches", "chills"]
    assert record["predictions"][0]["condition"] == "Influenza"


def test_export_csv_downloads_one_row_per_prediction(client):
    save(client, "sneezing, itchy eyes")
    response = client.get("/saved/export.csv")
    assert response.mimetype == "text/csv"
    assert "healthtrack-saved-results.csv" in response.headers["Content-Disposition"]
    lines = response.get_data(as_text=True).strip().splitlines()
    assert lines[0] == "id,created_at,symptoms,rank,condition,confidence,episode"
    assert ",Allergic Rhinitis," in lines[1]


# ---------- optional AI summary ----------
class FakeExplainer:
    def __init__(self, text):
        self.text, self.calls = text, 0

    def summarize(self, result):
        self.calls += 1
        return self.text


def ai_client(trained, tmp_path, explainer):
    app = create_app({
        "TESTING": True,
        "MODEL_PATH": str(trained["model_path"]),
        "METRICS_PATH": str(trained["metrics_path"]),
        "DB_PATH": str(tmp_path / "ai.db"),
        "LLM_EXPLAINER": explainer,
    })
    c = app.test_client()
    with c.session_transaction() as session:
        session["csrf"] = TOKEN
    return c


def test_no_ai_button_or_route_without_a_key(client):
    html = post(client, "/check", symptoms="fever, body aches, chills").get_data(as_text=True)
    assert "AI-generated summary" not in html
    assert post(client, "/summary", symptoms="fever").status_code == 404


def test_ai_summary_is_only_requested_on_demand_and_labelled(trained, tmp_path):
    fake = FakeExplainer("Your symptoms most closely match Influenza.")
    c = ai_client(trained, tmp_path, fake)
    html = post(c, "/check", symptoms="fever, body aches, chills").get_data(as_text=True)
    assert "Get an AI-generated summary" in html and fake.calls == 0
    html = post(c, "/summary", symptoms="fever, body aches, chills").get_data(as_text=True)
    assert fake.calls == 1
    assert "AI-generated summary" in html and "Your symptoms most closely match Influenza." in html
    assert "Influenza" in html  # the normal results are still there


def test_ai_failure_keeps_the_page_working(trained, tmp_path):
    c = ai_client(trained, tmp_path, FakeExplainer(None))
    response = post(c, "/summary", symptoms="fever, body aches, chills")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "not available right now" in html and "Top match" in html


def test_ai_summary_is_escaped(trained, tmp_path):
    c = ai_client(trained, tmp_path, FakeExplainer("<script>alert(1)</script>"))
    html = post(c, "/summary", symptoms="fever, body aches, chills").get_data(as_text=True)
    assert "<script>alert(1)" not in html


def test_summary_route_requires_csrf(trained, tmp_path):
    c = ai_client(trained, tmp_path, FakeExplainer("x"))
    assert c.post("/summary", data={"symptoms": "fever"}).status_code == 400


# ---------- who to see ----------
def test_home_form_offers_severity_choices(client):
    html = client.get("/").get_data(as_text=True)
    assert "How bad does it feel?" in html
    for level in ("mild", "moderate", "severe"):
        assert f'name="severity" value="{level}"' in html


def test_results_recommend_a_specialist_based_on_severity(client):
    html = post(client, "/check", symptoms="headache, nausea, sensitivity to light", severity="severe").get_data(as_text=True)
    assert "Who to see" in html
    assert "See a Neurologist soon" in html
    assert "Specialist: Neurologist" in html


def test_severity_is_carried_into_follow_up_answers(client):
    html = post(client, "/check", symptoms="fever, cough", severity="moderate").get_data(as_text=True)
    assert 'name="severity" value="moderate"' in html
    after = post(client, "/check", symptoms="fever, cough", severity="moderate", answer_no="chills").get_data(as_text=True)
    assert "Severity: <strong>moderate</strong>" in after


def test_severe_symptom_raises_severity_and_is_explained(client):
    html = post(client, "/check", symptoms="high fever, severe headache, pain behind eyes").get_data(as_text=True)
    assert "because you entered high fever, severe headache" in html


def test_invalid_severity_is_rejected_and_input_kept(client):
    response = post(client, "/check", symptoms="headache", severity="extreme")
    assert response.status_code == 400
    html = response.get_data(as_text=True)
    assert "Choose how bad it feels" in html and ">headache</textarea>" in html


# ---------- per-session ownership, expiry and privacy ----------
def make_app(trained, tmp_path, **config):
    return create_app({
        "TESTING": True,
        "MODEL_PATH": str(trained["model_path"]),
        "METRICS_PATH": str(trained["metrics_path"]),
        "DB_PATH": str(tmp_path / "own.db"),
        **config,
    })


def browser(app):
    c = app.test_client()
    with c.session_transaction() as session:
        session["csrf"] = TOKEN
    return c


def save_for(c, symptoms="fever, body aches, chills"):
    return c.post("/save", data={"csrf_token": TOKEN, "symptoms": symptoms})


def first_detail_url(c):
    return re.search(r'href="(/saved/\d+)"', c.get("/saved").get_data(as_text=True)).group(1)


def test_session_cannot_see_or_open_another_sessions_results(trained, tmp_path):
    app = make_app(trained, tmp_path)
    a, b = browser(app), browser(app)
    save_for(a)
    url = first_detail_url(a)
    assert "Influenza" in a.get(url).get_data(as_text=True)

    assert "Nothing saved yet" in b.get("/saved").get_data(as_text=True)
    assert b.get(url).status_code == 404  # guessing the id gets nothing
    assert "Influenza" not in b.get("/saved/export.json").get_data(as_text=True)
    assert "Influenza" not in b.get("/saved/export.csv").get_data(as_text=True)


def test_session_cannot_delete_another_sessions_result_by_guessing_its_id(trained, tmp_path):
    app = make_app(trained, tmp_path)
    a, b = browser(app), browser(app)
    save_for(a)
    result_id = first_detail_url(a).rsplit("/", 1)[1]
    assert b.post(f"/saved/{result_id}/delete", data={"csrf_token": TOKEN}).status_code == 404
    assert "Influenza" in a.get("/saved").get_data(as_text=True)


def test_the_owner_id_is_server_generated_and_ignores_user_input(trained, tmp_path):
    app = make_app(trained, tmp_path)
    a, b = browser(app), browser(app)
    save_for(a)
    # Sending an "owner" form field or query parameter must not let b become a.
    b.post("/save", data={"csrf_token": TOKEN, "symptoms": "sneezing, itchy eyes", "owner": "anything"})
    assert "Allergic Rhinitis" not in a.get("/saved?owner=x").get_data(as_text=True)
    assert "Influenza" not in b.get("/saved").get_data(as_text=True)


def test_exports_contain_only_the_callers_rows(trained, tmp_path):
    app = make_app(trained, tmp_path)
    a, b = browser(app), browser(app)
    save_for(a, "fever, body aches, chills")
    save_for(b, "sneezing, itchy eyes")
    records = b.get("/saved/export.json").get_json()["saved_results"]
    assert len(records) == 1 and records[0]["predictions"][0]["condition"] == "Allergic Rhinitis"


def test_expired_results_are_purged_on_access(trained, tmp_path):
    import sqlite3

    app = make_app(trained, tmp_path, RETENTION_DAYS=30)
    a = browser(app)
    save_for(a)
    old = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat(timespec="seconds")
    with sqlite3.connect(tmp_path / "own.db") as conn:
        conn.execute("UPDATE saved_results SET created_at = ?", (old,))
    assert "Nothing saved yet" in a.get("/saved").get_data(as_text=True)
    with sqlite3.connect(tmp_path / "own.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM saved_results").fetchone()[0] == 0


def test_retention_is_configurable_and_validated(trained, tmp_path):
    html = make_app(trained, tmp_path, RETENTION_DAYS=7).test_client().get("/privacy").get_data(as_text=True)
    assert "7 days" in html
    with pytest.raises(ValueError):
        make_app(trained, tmp_path, RETENTION_DAYS=0)


def test_privacy_page_states_what_is_stored_and_never_stored(client):
    html = client.get("/privacy").get_data(as_text=True)
    assert "What is stored" in html and "What is never stored" in html
    assert "30 days" in html and "no accounts" in html
    assert "never the symptoms you type" in html
    assert "AI summary" not in html  # only mentioned when the feature is switched on


def test_privacy_page_mentions_ai_summary_only_when_enabled(trained, tmp_path):
    app = make_app(trained, tmp_path, LLM_EXPLAINER=object())
    assert "AI summary" in app.test_client().get("/privacy").get_data(as_text=True)


def test_delete_all_removes_only_my_rows_and_needs_confirmation(trained, tmp_path):
    app = make_app(trained, tmp_path)
    a, b = browser(app), browser(app)
    save_for(a)
    save_for(a, "sneezing, itchy eyes")
    save_for(b)

    # Without the confirmation box nothing is deleted.
    page = a.post("/saved/delete-all", data={"csrf_token": TOKEN}, follow_redirects=True).get_data(as_text=True)
    assert "Tick the box to confirm" in page
    assert "Allergic Rhinitis" in a.get("/saved").get_data(as_text=True)

    page = a.post("/saved/delete-all", data={"csrf_token": TOKEN, "confirm": "yes"}, follow_redirects=True).get_data(as_text=True)
    assert "Deleted 2 saved results" in page
    assert "Nothing saved yet" in a.get("/saved").get_data(as_text=True)
    assert "Influenza" in b.get("/saved").get_data(as_text=True)  # b untouched


def test_delete_all_requires_csrf(client):
    assert client.post("/saved/delete-all", data={"confirm": "yes"}).status_code == 400


def test_footer_links_to_privacy_page(client):
    assert 'href="/privacy"' in client.get("/").get_data(as_text=True)


# ---------- duration, onset and severity score ----------
def test_home_form_has_the_optional_detail_fields(client):
    html = client.get("/").get_data(as_text=True)
    assert 'name="duration_value"' in html and 'name="duration_unit"' in html
    assert 'name="severity_score"' in html
    assert 'name="onset" value="sudden"' in html
    assert "never less" in html  # tells the user these can only make advice more cautious


def test_fever_for_days_raises_the_level_and_the_page_says_why(client):
    html = post(client, "/check", symptoms="fever, cough, body aches", severity="mild",
                duration_value="4", duration_unit="days").get_data(as_text=True)
    assert "Care level raised to see a doctor." in html
    assert "Raised because: fever for 4 days." in html


def test_no_raised_notice_when_the_details_change_nothing(client):
    html = post(client, "/check", symptoms="sneezing, runny nose", severity="mild", severity_score="2").get_data(as_text=True)
    assert "Raised because" not in html


def test_sudden_severe_headache_shows_the_urgent_banner(client):
    html = post(client, "/check", symptoms="severe headache", onset="sudden").get_data(as_text=True)
    assert 'class="urgent" role="alert"' in html
    assert "A sudden severe headache needs urgent medical assessment." in html


@pytest.mark.parametrize(
    "field, value",
    [("duration_value", "0"), ("duration_value", "abc"), ("severity_score", "11"), ("onset", "soonish"), ("duration_unit", "weeks")],
)
def test_invalid_details_are_rejected_and_the_input_is_kept(client, field, value):
    extra = {field: value}
    if field == "duration_unit":
        extra["duration_value"] = "2"
    response = post(client, "/check", symptoms="headache, nausea", **extra)
    assert response.status_code == 400
    html = response.get_data(as_text=True)
    assert ">headache, nausea</textarea>" in html
    assert 'role="alert"' in html


def test_details_are_carried_into_follow_up_answers(client):
    html = post(client, "/check", symptoms="fever, cough", duration_value="4", duration_unit="days",
                onset="gradual", severity_score="6").get_data(as_text=True)
    assert 'name="duration_value" value="4"' in html
    assert 'name="onset" value="gradual"' in html and 'name="severity_score" value="6"' in html
    after = post(client, "/check", symptoms="fever, cough", severity="mild", duration_value="4", duration_unit="days",
                 answer_no="chills").get_data(as_text=True)
    assert "Raised because: fever for 4 days" in after  # still applied after an answer


# ---------- calibration and unusual combinations ----------
def test_model_page_shows_the_reliability_table_and_its_caveat(client):
    html = client.get("/model").get_data(as_text=True)
    assert "Are the confidence scores reliable?" in html
    assert "Expected calibration error" in html and "Temperature" in html
    assert 'class="data-table reliability"' in html and "<meter" in html
    assert "not to real patients" in html or "synthetic data generator" in html
    assert "Unusual symptom combinations" in html and "coarse guard" in html
    assert "style=" not in html  # still no inline styles


def test_unusual_combination_page_explains_and_does_not_rank(client):
    html = post(client, "/check", symptoms="nosebleed, itching, loss of smell").get_data(as_text=True)
    assert "unusual" in html and "Top match" not in html
    assert "Save result" not in html


def test_unusual_combination_through_the_api_is_a_422(client):
    r = client.post("/api/predict", json={"symptoms": ["nosebleed", "itching", "loss of smell"]})
    assert r.status_code == 422 and "unusual" in r.get_json()["message"]


# ---------- negation and typo confirm step ----------
def test_negation_shows_the_reading_first_and_does_not_predict(client):
    response = post(client, "/check", symptoms="no fever, chills, body aches")
    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert "Is this what you meant?" in html and "Nothing has been checked yet" in html
    assert "Symptoms you said you do not have" in html and "Top match" not in html
    assert 'name="confirmed" value="yes"' in html


def test_confirming_a_negation_rules_the_symptom_out_and_predicts(client):
    html = post(client, "/check", symptoms="no chills, fever, cough", confirmed="yes").get_data(as_text=True)
    assert "Not present: chills" in html and "Based on: fever, cough" in html
    assert "COVID-19" in html


def test_typo_is_offered_never_silently_corrected(client):
    html = post(client, "/check", symptoms="hedache, nausea").get_data(as_text=True)
    assert "Did you mean" in html and "<strong>headache</strong>" in html
    assert "required" in html  # the user has to choose; no default
    assert "Top match" not in html


def test_unconfirmed_typo_is_left_out_of_the_result(client):
    html = post(client, "/check", symptoms="hedache, fever, chills", confirmed="yes", fix1="skip").get_data(as_text=True)
    assert "Based on: fever, chills" in html and "headache" not in html.split("Based on:")[1].split("</p>")[0]


def test_confirmed_typo_is_used(client):
    html = post(client, "/check", symptoms="hedache, nausea, sensitivity to light", confirmed="yes",
                fix1="hedache=>headache").get_data(as_text=True)
    assert "Based on: headache, nausea, sensitivity to light" in html and "Migraine" in html


def test_a_forged_correction_is_ignored(client):
    html = post(client, "/check", symptoms="hedache, fever", confirmed="yes", fix1="hedache=>chest pain").get_data(as_text=True)
    assert "chest pain" not in html.split("Based on:")[1].split("</p>")[0]


def test_only_negations_gives_a_clear_error_not_a_crash(client):
    response = post(client, "/check", symptoms="no fever", confirmed="yes")
    assert response.status_code == 400 and "at least one symptom" in response.get_data(as_text=True)


def test_edit_returns_to_the_form_with_the_text_and_details_kept(client):
    html = post(client, "/edit", symptoms="no fever, chills", severity="moderate", duration_value="3").get_data(as_text=True)
    assert ">no fever, chills</textarea>" in html
    assert 'value="3"' in html


def test_details_survive_the_confirm_step(client):
    html = post(client, "/check", symptoms="no chills, fever, cough", severity="mild", duration_value="4",
                duration_unit="days").get_data(as_text=True)
    assert 'name="duration_value" value="4"' in html and 'name="severity" value="mild"' in html


def test_confirm_step_requires_csrf_and_rejects_script_text(client):
    assert client.post("/check", data={"symptoms": "no fever"}).status_code == 400
    assert post(client, "/check", symptoms="no fever<script>").status_code == 400
    assert client.post("/edit", data={"symptoms": "x"}).status_code == 400


def test_negating_a_red_flag_symptom_cannot_hide_a_red_flag_the_user_also_entered(client):
    html = post(client, "/check", symptoms="chest pain, shortness of breath, no chest pain", confirmed="yes").get_data(as_text=True)
    assert 'class="urgent" role="alert"' in html  # still treated as present


# ---------- age group ----------
def test_home_form_offers_an_age_group_that_can_be_skipped(client):
    html = client.get("/").get_data(as_text=True)
    assert 'name="age_band"' in html and "Prefer not to say" in html
    for band in ("under 1", "1-17", "18-64", "65+"):
        assert f'value="{band}"' in html
    assert "never less" in html


def test_infant_result_raises_the_level_lists_why_and_hides_unlikely_conditions(client):
    html = post(client, "/check", symptoms="headache, dizziness, fatigue", severity="mild", age_band="under 1").get_data(as_text=True)
    assert "Raised because: any symptom in a baby under 1" in html
    assert "Not shown for this age group" in html and "Hypertension" in html.split("Not shown for this age group")[1][:200]
    assert "The other scores are unchanged" in html


def test_age_group_is_carried_through_the_confirm_step_and_follow_ups(client):
    confirm = post(client, "/check", symptoms="no chills, cough", age_band="65+").get_data(as_text=True)
    assert 'name="age_band" value="65+"' in confirm
    html = post(client, "/check", symptoms="no chills, fever, cough", confirmed="yes", age_band="65+", severity="mild").get_data(as_text=True)
    assert "Raised because: any symptom at age 65 or over" in html
    assert 'name="age_band" value="65+"' in html  # still there for the next follow-up answer


def test_invalid_age_group_is_rejected(client):
    response = post(client, "/check", symptoms="cough", age_band="teenager")
    assert response.status_code == 400 and "age group" in response.get_data(as_text=True)


def test_age_group_is_not_stored_with_a_saved_result(client):
    post(client, "/check", symptoms="cough", age_band="65+")
    client.post("/save", data={"csrf_token": TOKEN, "symptoms": "cough"})
    assert "65+" not in client.get("/saved/export.json").get_data(as_text=True)


# ---------- symptom diary ----------
def save_episode(c, symptoms, episode):
    return c.post("/save", data={"csrf_token": TOKEN, "symptoms": symptoms, "episode": episode}, follow_redirects=True)


def test_saving_with_an_episode_name_opens_its_timeline(client):
    html = save_episode(client, "fever, body aches, chills", "Flu December").get_data(as_text=True)
    assert "<h1>Flu December</h1>" in html and "Symptoms by day" in html
    assert "Top match: Influenza" in html and "Day by day" in html


def test_timeline_shows_a_matrix_and_what_changed_between_days(trained, tmp_path):
    import sqlite3

    app = make_app(trained, tmp_path)
    c = browser(app)
    save_episode(c, "fever, body aches, chills", "Flu")
    save_episode(c, "fever, cough", "flu")  # same episode, different case
    with sqlite3.connect(tmp_path / "own.db") as conn:  # move the first entry back a day
        conn.execute("UPDATE saved_results SET created_at = '2026-11-28T09:00:00+00:00' WHERE id = 1")
    html = c.get("/diary/timeline?name=Flu").get_data(as_text=True)
    assert html.index("2026-11-28") < html.index(datetime.now(timezone.utc).date().isoformat())
    assert "New: <strong>cough</strong>" in html and "Not reported today: body aches, chills" in html
    assert 'class="data-table diary-matrix"' in html and "not reported" in html


def test_diary_lists_episodes_and_nav_has_a_link(client):
    assert "No episodes yet" in client.get("/diary").get_data(as_text=True)
    save_episode(client, "sneezing, itchy eyes", "Hay fever")
    page = client.get("/diary").get_data(as_text=True)
    assert "Hay fever" in page and "1 saved check" in page and 'href="/diary"' in page


def test_save_form_offers_existing_episodes_as_suggestions(client):
    save_episode(client, "sneezing, itchy eyes", "Hay fever")
    html = post(client, "/check", symptoms="fever, cough").get_data(as_text=True)
    assert 'name="episode"' in html and '<option value="Hay fever">' in html


def test_sessions_cannot_see_each_others_episodes(trained, tmp_path):
    app = make_app(trained, tmp_path)
    a, b = browser(app), browser(app)
    save_episode(a, "fever, body aches, chills", "Private flu")
    assert a.get("/diary/timeline?name=Private flu").status_code == 200
    assert b.get("/diary/timeline?name=Private flu").status_code == 404
    assert "Private flu" not in b.get("/diary").get_data(as_text=True)
    assert "Private flu" not in b.get("/saved/export.json").get_data(as_text=True)


def test_expired_entries_leave_the_diary(trained, tmp_path):
    import sqlite3

    app = make_app(trained, tmp_path, RETENTION_DAYS=30)
    c = browser(app)
    save_episode(c, "fever, body aches, chills", "Old flu")
    old = (datetime.now(timezone.utc) - timedelta(days=31)).isoformat(timespec="seconds")
    with sqlite3.connect(tmp_path / "own.db") as conn:
        conn.execute("UPDATE saved_results SET created_at = ?", (old,))
    assert c.get("/diary/timeline?name=Old flu").status_code == 404 and "No episodes yet" in c.get("/diary").get_data(as_text=True)


def test_delete_all_removes_my_episodes_only(trained, tmp_path):
    app = make_app(trained, tmp_path)
    a, b = browser(app), browser(app)
    save_episode(a, "fever, body aches, chills", "Mine")
    save_episode(b, "fever, body aches, chills", "Theirs")
    a.post("/saved/delete-all", data={"csrf_token": TOKEN, "confirm": "yes"})
    assert a.get("/diary/timeline?name=Mine").status_code == 404
    assert b.get("/diary/timeline?name=Theirs").status_code == 200


def test_invalid_episode_names_are_rejected_and_nothing_is_saved(client):
    html = save_episode(client, "fever, body aches, chills", "<script>alert(1)</script>").get_data(as_text=True)
    assert "Episode names can use" in html and "<script>alert(1)" not in html
    assert "Nothing saved yet" in client.get("/saved").get_data(as_text=True)


def test_timeline_for_an_unknown_or_malformed_name_is_a_404(client):
    assert client.get("/diary/timeline?name=Nope").status_code == 404
    assert client.get("/diary/timeline").status_code == 404
    assert client.get("/diary/timeline?name=<b>x</b>").status_code == 404


def test_episode_appears_on_saved_list_detail_and_in_exports(client):
    save_episode(client, "fever, body aches, chills", "Flu December")
    assert "Diary: Flu December" in client.get("/saved").get_data(as_text=True)
    detail_url = re.search(r'href="(/saved/\d+)"', client.get("/saved").get_data(as_text=True)).group(1)
    assert "Diary episode: Flu December" in client.get(detail_url).get_data(as_text=True)
    assert client.get("/saved/export.json").get_json()["saved_results"][0]["episode"] == "Flu December"
    assert client.get("/saved/export.csv").get_data(as_text=True).splitlines()[1].endswith(",Flu December")


def test_privacy_page_mentions_the_episode_name(client):
    assert "diary episode name" in client.get("/privacy").get_data(as_text=True)


def test_timeline_title_uses_the_spelling_first_used(client):
    save_episode(client, "fever, body aches, chills", "Flu December")
    save_episode(client, "fever, cough", "flu december")
    assert "<h1>Flu December</h1>" in client.get("/diary/timeline?name=FLU DECEMBER").get_data(as_text=True)


# ---------- FHIR-style export ----------
def test_fhir_export_downloads_a_valid_bundle_for_my_result(client):
    from healthtrack.fhir import validate_bundle

    save(client, "fever, body aches, chills")
    detail_url = re.search(r'href="(/saved/\d+)"', client.get("/saved").get_data(as_text=True)).group(1)
    response = client.get(f"{detail_url}/export.fhir.json")
    assert response.status_code == 200
    assert response.mimetype == "application/fhir+json"
    assert "healthtrack-result-" in response.headers["Content-Disposition"] and "attachment" in response.headers["Content-Disposition"]
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    bundle = response.get_json(force=True)
    assert validate_bundle(bundle) == []
    assert [o["resource"]["code"]["text"] for o in bundle["entry"][:3]] == ["fever", "body aches", "chills"]
    assert bundle["entry"][3]["resource"]["code"]["text"] == "Influenza"


def test_fhir_export_is_linked_from_the_detail_page_with_the_illustrative_label(client):
    save(client, "fever, body aches, chills")
    url = re.search(r'href="(/saved/\d+)"', client.get("/saved").get_data(as_text=True)).group(1)
    html = client.get(url).get_data(as_text=True)
    assert f'href="{url}/export.fhir.json"' in html and "not a validated FHIR profile" in html


def test_another_session_cannot_download_my_fhir_export(trained, tmp_path):
    app = make_app(trained, tmp_path)
    a, b = browser(app), browser(app)
    save_for(a)
    url = first_detail_url(a)
    assert a.get(f"{url}/export.fhir.json").status_code == 200
    assert b.get(f"{url}/export.fhir.json").status_code == 404  # guessing the id gets nothing


def test_fhir_export_of_an_unknown_id_is_a_404(client):
    assert client.get("/saved/9999/export.fhir.json").status_code == 404
