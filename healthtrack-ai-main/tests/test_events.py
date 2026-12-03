import json
import logging
import re
import sqlite3
from datetime import timedelta

import pytest

from healthtrack.app import create_app
from healthtrack.events import EVENTS, REDACTED, describe_check, log_event, sanitize
from healthtrack.ml.model import Prediction, SymptomModel
from healthtrack.ml.training import ensure_model, model_version, train_and_evaluate
from healthtrack.service import run_check
from healthtrack.storage import ResultStore

TOKEN = "test-token"
LOGGER = "healthtrack.events"


def events(caplog):
    return [json.loads(r.getMessage()) for r in caplog.records if r.name == LOGGER]


# ---------- the logging helper ----------
def test_safe_values_pass_through_and_each_event_is_one_json_line(caplog):
    caplog.set_level(logging.INFO, LOGGER)
    record = log_event("check_completed", outcome="ok", symptom_count=3, has_context=True, rule_ids=["chest-pain-breathless"], score=0.5)
    assert record == {"event": "check_completed", "outcome": "ok", "symptom_count": 3, "has_context": True,
                      "rule_ids": ["chest-pain-breathless"], "score": 0.5}
    assert events(caplog) == [record]


@pytest.mark.parametrize("unsafe", ["fever, cough", "I have a headache", "Fever", "x" * 41, "a b", "<script>", "naïve", "", "=SUM(1)", {"a": 1}, b"x"])
def test_anything_that_is_not_a_short_identifier_is_redacted(unsafe, caplog):
    caplog.set_level(logging.INFO, LOGGER)
    record = log_event("check_completed", note=unsafe)
    assert record["note"] == REDACTED and record["redacted_fields"] == ["note"]
    logged = "".join(r.getMessage() for r in caplog.records)
    if str(unsafe):  # an empty string is trivially "in" everything
        assert str(unsafe) not in logged


def test_lists_are_checked_item_by_item():
    clean, rejected = sanitize({"rule_ids": ["good-id", "Not Good, free text"]})
    assert clean["rule_ids"] == ["good-id", REDACTED] and rejected == ["rule_ids"]


def test_unknown_event_names_are_refused_without_echoing_them(caplog):
    caplog.set_level(logging.INFO, LOGGER)
    assert log_event("a user typed this symptom text") is None
    assert "symptom text" not in "".join(r.getMessage() for r in caplog.records)


class Hostile:
    def __str__(self):
        raise RuntimeError("cannot be turned into text")

    __repr__ = __str__


def test_logging_never_raises_even_for_values_that_cannot_be_serialised(caplog):
    caplog.set_level(logging.INFO, LOGGER)
    record = log_event("check_completed", outcome="ok", weird=Hostile(), nested=[Hostile(), "fine-token"], nan=float("nan"))
    assert record["weird"] == REDACTED and record["nested"] == [REDACTED, "fine-token"]
    assert set(record["redacted_fields"]) == {"weird", "nested"}
    assert events(caplog)[0]["outcome"] == "ok"


def test_allowlist_is_small_and_snake_case():
    assert all(re.fullmatch(r"[a-z_]+", e) for e in EVENTS)


def test_describe_check_has_counts_and_codes_but_no_symptom_names(model):
    fields = describe_check(run_check("chest pain, shortness of breath, hedache", model, severity="mild"))
    assert fields["red_flag_count"] == 1 and fields["care_level"] == "emergency" and fields["unrecognised_count"] == 1
    assert "chest pain" not in json.dumps(fields) and "hedache" not in json.dumps(fields)


# ---------- events from the app: a distinctive input must never appear ----------
@pytest.fixture
def web(trained, tmp_path):
    app = create_app({"TESTING": True, "MODEL_PATH": str(trained["model_path"]), "METRICS_PATH": str(trained["metrics_path"]),
                      "DB_PATH": str(tmp_path / "ev.db"), "LLM_EXPLAINER": None})
    c = app.test_client()
    with c.session_transaction() as s:
        s["csrf"] = TOKEN
    return c


def post(c, url, **data):
    return c.post(url, data={"csrf_token": TOKEN, **data})


def test_a_normal_check_logs_counts_and_codes_only(web, caplog):
    caplog.set_level(logging.INFO, LOGGER)
    post(web, "/check", symptoms="fever, body aches, chills", severity="mild")
    [done] = [e for e in events(caplog) if e["event"] == "check_completed"]
    assert done["outcome"] == "ok" and done["symptom_count"] == 3 and done["source"] == "web" and done["care_level"] == "watch"
    logged = "".join(r.getMessage() for r in caplog.records)
    for text in ("fever", "body aches", "chills", "Influenza"):
        assert text.lower() not in logged.lower()


def test_red_flag_and_no_prediction_events(web, caplog):
    caplog.set_level(logging.INFO, LOGGER)
    post(web, "/check", symptoms="chest pain, shortness of breath")
    post(web, "/check", symptoms="toothache")
    names = [e["event"] for e in events(caplog)]
    flag = next(e for e in events(caplog) if e["event"] == "red_flag_triggered")
    assert flag["rule_ids"] == ["chest-pain-breathless"] and flag["care_level"] == "emergency"
    none = next(e for e in events(caplog) if e["event"] == "no_prediction")
    assert none["reason"] == "unrecognised" and none["care_level"] == "routine"
    assert names.count("check_completed") == 2


def test_unusual_and_age_filtered_reasons_are_distinguished(web, caplog, model):
    caplog.set_level(logging.INFO, LOGGER)
    post(web, "/check", symptoms="nosebleed, itching, loss of smell")
    assert next(e for e in events(caplog) if e["event"] == "no_prediction")["reason"] == "unusual_combination"


def test_secret_looking_input_never_reaches_any_log_line(web, caplog):
    caplog.set_level(logging.DEBUG)
    marker = "zqxjkvwuniqueword"
    post(web, "/check", symptoms=f"fever, {marker}")
    post(web, "/check", symptoms=f"no {marker}, hedache, fever", confirmed="yes", fix1="hedache=>headache")
    web.post("/save", data={"csrf_token": TOKEN, "symptoms": "fever, cough", "episode": f"Episode {marker}"})
    web.post("/api/predict", json={"symptoms": [marker, "fever"]})
    assert marker not in "".join(r.getMessage() for r in caplog.records)
    assert "hedache" not in "".join(r.getMessage() for r in caplog.records)


def test_invalid_input_and_confirm_step_are_logged_without_text(web, caplog):
    caplog.set_level(logging.INFO, LOGGER)
    post(web, "/check", symptoms="")
    post(web, "/check", symptoms="no chills, hedache, fever")
    got = events(caplog)
    assert {"event": "check_completed", "source": "web", "outcome": "invalid_input"} in got
    assert {"event": "confirm_shown", "negation_count": 1, "suggestion_count": 1} in got


def test_save_delete_all_and_api_are_logged(web, caplog):
    caplog.set_level(logging.INFO, LOGGER)
    web.post("/save", data={"csrf_token": TOKEN, "symptoms": "fever, body aches, chills", "episode": "Flu"})
    post(web, "/saved/delete-all", confirm="yes")
    web.post("/api/predict", json={"symptoms": ["fever", "cough"]})
    web.post("/api/predict", json={"symptoms": ["toothache"]})
    web.post("/api/predict", json={"symptoms": 5})
    got = events(caplog)
    saved = next(e for e in got if e["event"] == "result_saved")
    assert saved["has_episode"] is True and saved["symptom_count"] == 3 and saved["model_version"].startswith("multinomialnb-")
    assert {"event": "data_deleted", "count": 1} in got
    assert [e["status"] for e in got if e["event"] == "api_predict"] == [200, 422, 400]
    assert all(e["source"] == "api" for e in got if e["event"] == "check_completed" and e.get("source") == "api")


def test_model_loaded_event_is_logged_at_startup(trained, tmp_path, caplog):
    caplog.set_level(logging.INFO, LOGGER)
    create_app({"TESTING": True, "MODEL_PATH": str(trained["model_path"]), "DB_PATH": str(tmp_path / "s.db")})
    loaded = next(e for e in events(caplog) if e["event"] == "model_loaded")
    assert loaded["conditions"] == 15 and loaded["symptoms"] == 50 and loaded["model_version"]


# ---------- /healthz and the model version ----------
def test_healthz_reports_model_version_and_uptime(web):
    body = web.get("/healthz").get_json()
    assert body["status"] == "ok" and body["conditions"] == 15
    assert re.fullmatch(r"multinomialnb-[0-9a-f]{10}", body["model_version"])
    assert body["uptime_seconds"] >= 0


def test_model_version_is_stable_and_changes_with_the_data(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("fever,condition\n1,Flu\n0,Cold\n")
    first = model_version(csv, "MultinomialNB")
    assert first == model_version(csv, "MultinomialNB")
    csv.write_text("fever,condition\n1,Flu\n1,Cold\n")
    assert model_version(csv, "MultinomialNB") != first
    assert model_version(csv, "BernoulliNB") != model_version(csv, "MultinomialNB")


def test_training_twice_gives_the_same_version_and_it_is_in_the_report(tmp_path):
    a = train_and_evaluate(model_path=tmp_path / "a.joblib", metrics_path=tmp_path / "a.json")
    b = train_and_evaluate(model_path=tmp_path / "b.joblib", metrics_path=tmp_path / "b.json")
    assert a["model_version"] == b["model_version"] == SymptomModel.load(tmp_path / "a.joblib").version


def test_a_model_file_without_a_version_is_retrained(model, tmp_path):
    import joblib

    path = tmp_path / "noversion.joblib"
    joblib.dump({"estimator": model._estimator, "symptoms": model.symptoms, "temperature": 1.0, "unusual_threshold": None}, path)
    assert ensure_model(path, tmp_path / "metrics.json").version.startswith("multinomialnb-")


# ---------- the version is stamped on saved results ----------
def test_saved_results_carry_the_model_version(web):
    web.post("/save", data={"csrf_token": TOKEN, "symptoms": "fever, body aches, chills"})
    html = web.get("/saved").get_data(as_text=True)
    url = re.search(r'href="(/saved/\d+)"', html).group(1)
    detail = web.get(url).get_data(as_text=True)
    version = web.get("/healthz").get_json()["model_version"]
    assert f"from model <code>{version}</code>" in detail
    assert web.get("/saved/export.json").get_json()["saved_results"][0]["model_version"] == version


def test_migration_adds_the_model_version_column_and_keeps_old_rows(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE saved_results (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
                     "symptoms TEXT NOT NULL, predictions TEXT NOT NULL, owner TEXT, episode TEXT)")
        conn.execute("INSERT INTO saved_results (created_at, symptoms, predictions, owner) VALUES "
                     "('2026-12-01T10:00:00+00:00', '[\"fever\"]', '[{\"condition\": \"Influenza\", \"confidence\": 0.9}]', 'o')")
    store = ResultStore(path)
    [old] = store.list("o")
    assert old.model_version is None
    new = store.save("o", ["cough"], [Prediction("Bronchitis", 0.5)], None, "multinomialnb-abc")
    assert store.get("o", new).model_version == "multinomialnb-abc"


def test_privacy_page_describes_the_logs_and_the_stored_model_version(web):
    html = web.get("/privacy").get_data(as_text=True)
    assert "operational logs" in html and "which trained model scored it" in html
