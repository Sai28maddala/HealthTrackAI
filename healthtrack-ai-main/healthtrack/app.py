"""Flask application factory and routes."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import time
from datetime import timedelta
from pathlib import Path

from flask import Flask, Response, abort, flash, redirect, render_template, request, session, url_for

from healthtrack.api import create_api_blueprint
from healthtrack.context import AGE_BANDS, DURATION_UNITS, ONSETS, parse_context
from healthtrack.diary import build_timeline, clean_episode
from healthtrack.events import configure_logging, log_check, log_event
from healthtrack.fhir import to_fhir_bundle
from healthtrack.followup import apply_answer, describe_answer
from healthtrack.interpret import interpret
from healthtrack.privacy import DEFAULT_RETENTION_DAYS, owner_id, retention_days
from healthtrack.ratelimit import RateLimiter
from healthtrack.referrals import CONDITION_SPECIALISTS, SEVERITY_LEVELS, URGENCY_LABELS
from healthtrack.saved_results import clean_query, filter_results, to_csv, to_records
from healthtrack.insights import build_insights, load_metrics
from healthtrack.llm_explainer import create_explainer
from healthtrack.ml.training import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, ensure_model
from healthtrack.safety import URGENT_ADVICE
from healthtrack.service import SymptomInputError, run_check
from healthtrack.storage import ResultStore
from healthtrack.symptoms import MAX_SYMPTOMS

ROOT = Path(__file__).resolve().parents[1]
# Optional form fields carried between pages (confirm step, follow-up answers).
CASE_FIELDS = ("severity", "duration_value", "duration_unit", "onset", "severity_score", "age_band")

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "form-action 'self'; frame-ancestors 'none'; base-uri 'self'"
)


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        # Never hard-code a secret: use the environment, else a random per-process key.
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        DB_PATH=os.environ.get("DB_PATH", str(ROOT / "instance" / "healthtrack.db")),
        MODEL_PATH=os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)),
        METRICS_PATH=os.environ.get("METRICS_PATH", str(DEFAULT_METRICS_PATH)),
        MAX_CONTENT_LENGTH=16 * 1024,
        RETENTION_DAYS=os.environ.get("RETENTION_DAYS", DEFAULT_RETENTION_DAYS),  # saved results expire after this
        SESSION_COOKIE_SAMESITE="Lax",
        API_RATE_LIMIT=30,  # requests per client IP ...
        API_RATE_WINDOW=60,  # ... per this many seconds
    )
    if test_config:
        app.config.update(test_config)

    retention = retention_days(app.config["RETENTION_DAYS"])
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=retention)  # the anonymous id outlives the browser tab
    configure_logging(os.environ.get("EVENT_LOG", "1") != "0")
    started = time.monotonic()
    model = ensure_model(Path(app.config["MODEL_PATH"]), Path(app.config["METRICS_PATH"]))
    log_event("model_loaded", model_version=model.version, symptoms=len(model.symptoms), conditions=len(model.conditions))
    store = ResultStore(app.config["DB_PATH"])
    limiter = RateLimiter(app.config["API_RATE_LIMIT"], app.config["API_RATE_WINDOW"])
    app.register_blueprint(create_api_blueprint(model, limiter))
    # Tests inject a fake (or None) through config; otherwise it is on only if ANTHROPIC_API_KEY is set.
    explainer = (
        app.config["LLM_EXPLAINER"] if "LLM_EXPLAINER" in app.config else create_explainer(model.conditions)
    )

    # ---------- CSRF + security headers ----------
    def csrf_token() -> str:
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        return session["csrf"]

    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.before_request
    def verify_csrf() -> None:
        # The JSON API uses a different defence (JSON-only content type); see api.py.
        if request.method == "POST" and request.blueprint != "api":
            sent = request.form.get("csrf_token", "")
            if not hmac.compare_digest(sent, session.get("csrf", "")):
                abort(400, description="Your session expired. Reload the page and try again.")

    @app.after_request
    def set_security_headers(response):
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    # ---------- routes ----------
    def render_form(raw: str = "", error: str | None = None, form=None) -> str:
        form = form or {}
        return render_template(
            "index.html", suggestions=model.symptoms, raw=raw, error=error, form=form,
            severity=form.get("severity"), severity_levels=SEVERITY_LEVELS,
            duration_units=DURATION_UNITS, onsets=ONSETS, age_bands=AGE_BANDS,
            symptom_count=len(model.symptoms), condition_count=len(model.conditions),
            max_symptoms=MAX_SYMPTOMS,
        )

    @app.get("/")
    def index():
        return render_form()

    def render_results(result, **extra) -> str:
        return render_template(
            "results.html", result=result,
            symptoms_value=", ".join(result.known), ruled_out_value=", ".join(result.ruled_out),
            urgent_advice=URGENT_ADVICE, ai_enabled=explainer is not None,
            specialists=CONDITION_SPECIALISTS, urgency_labels=URGENCY_LABELS,
            episodes=[e.name for e in store.episodes(session["owner"])] if "owner" in session else [], **extra,
        )

    @app.post("/check")
    def check():
        form = request.form
        typed = form.get("symptoms", "")
        extra_ruled_out: list[str] = []
        try:
            parse_context(form)  # report bad details before anything else
            reading = interpret(typed, model.vocabulary)
            if form.get("confirmed") != "yes" and reading.needs_confirmation:
                log_event(
                    "confirm_shown",
                    negation_count=sum(i.negated for i in reading.items),
                    suggestion_count=sum(i.status == "suggested" for i in reading.items),
                )
                return render_template("confirm.html", reading=reading, typed=typed, form=form, case_fields=CASE_FIELDS)
            if form.get("confirmed") == "yes":
                accepted = {tuple(v.split("=>", 1)) for k, v in form.items() if k.startswith("fix") and "=>" in v}
                resolved = reading.resolve(accepted)
                form = {**form, "symptoms": resolved.text}
                extra_ruled_out = resolved.negated
            raw, ruled_out = apply_answer(form, model.vocabulary)
            ruled_out = list(dict.fromkeys([*ruled_out, *extra_ruled_out]))
            result = run_check(raw, model, ruled_out, form.get("severity"), parse_context(form))
        except SymptomInputError as error:
            log_event("check_completed", source="web", outcome="invalid_input")
            return render_form(typed, str(error), form), 400
        answered = "answer_yes" in form or "answer_no" in form
        log_check(result, "web", confirmed=form.get("confirmed") == "yes", followup_answer=answered)
        return render_results(result, effect=describe_answer(form, model, result.predictions))

    @app.post("/edit")
    def edit_input():
        return render_form(request.form.get("symptoms", ""), None, request.form)

    @app.post("/summary")
    def summary():
        # Recompute from the symptom text (as /save does); only then ask the LLM to summarise it.
        if explainer is None:
            abort(404)
        raw, ruled_out = apply_answer(request.form, model.vocabulary)
        try:
            result = run_check(raw, model, ruled_out, request.form.get("severity"), parse_context(request.form))
        except SymptomInputError as error:
            return render_form(raw, str(error), request.form), 400
        text = explainer.summarize(result)
        log_event("ai_summary", available=text is not None)
        return render_results(result, ai_summary=text, ai_failed=text is None)

    def current_owner() -> str:
        """Anonymous id of this browser; also removes expired rows so they never linger or show up."""
        session.permanent = True
        store.purge_expired(retention)
        return owner_id(session)

    @app.post("/save")
    def save():
        # Re-run the prediction server-side; never trust scores sent by the browser.
        try:
            episode = clean_episode(request.form.get("episode"))
            result = run_check(request.form.get("symptoms", ""), model)
        except SymptomInputError as error:
            flash(str(error), "error")
            return redirect(url_for("index"))
        if not result.ok:
            flash("There is nothing to save because no prediction could be made.", "error")
            return redirect(url_for("index"))
        store.save(current_owner(), result.known, result.predictions, episode, model.version)
        log_event("result_saved", symptom_count=len(result.known), has_episode=episode is not None, model_version=model.version)
        flash("Result saved.", "success")
        return redirect(url_for("diary_timeline", name=episode) if episode else url_for("saved"))

    @app.get("/diary")
    def diary():
        return render_template("diary.html", episodes=store.episodes(current_owner()))

    @app.get("/diary/timeline")
    def diary_timeline():
        try:
            name = clean_episode(request.args.get("name"))
        except SymptomInputError:
            abort(404)
        rows = store.list(current_owner(), name) if name else []
        if not rows:
            abort(404)
        return render_template("timeline.html", name=rows[-1].episode, timeline=build_timeline(rows))  # first-used spelling

    @app.get("/saved")
    def saved():
        everything = store.list(current_owner())
        query = clean_query(request.args.get("q"))
        return render_template(
            "saved.html", results=filter_results(everything, query), total=len(everything), query=query
        )

    @app.get("/saved/<int:result_id>")
    def saved_detail(result_id: int):
        result = store.get(current_owner(), result_id)
        if result is None:
            abort(404)
        return render_template("saved_detail.html", r=result)

    def download(body: str, mimetype: str, filename: str) -> Response:
        return Response(body, mimetype=mimetype, headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @app.get("/saved/export.json")
    def export_json():
        body = json.dumps({"saved_results": to_records(store.list(current_owner()))}, indent=2)
        return download(body, "application/json", "healthtrack-saved-results.json")

    @app.get("/saved/export.csv")
    def export_csv():
        return download(to_csv(store.list(current_owner())), "text/csv", "healthtrack-saved-results.csv")

    @app.get("/saved/<int:result_id>/export.fhir.json")
    def export_fhir(result_id: int):
        result = store.get(current_owner(), result_id)
        if result is None:
            abort(404)
        body = json.dumps(to_fhir_bundle(result), indent=2)
        return download(body, "application/fhir+json", f"healthtrack-result-{result_id}.fhir.json")

    @app.post("/saved/<int:result_id>/delete")
    def delete_saved(result_id: int):
        if not store.delete(current_owner(), result_id):
            abort(404)  # also what another session gets when it guesses this id
        flash("Saved result deleted.", "success")
        return redirect(url_for("saved"))

    @app.post("/saved/delete-all")
    def delete_all_saved():
        if request.form.get("confirm") != "yes":
            flash("Tick the box to confirm before deleting everything.", "error")
            return redirect(url_for("privacy"))
        count = store.delete_all(current_owner())
        log_event("data_deleted", count=count)
        flash(f"Deleted {count} saved result{'s' if count != 1 else ''}.", "success")
        return redirect(url_for("privacy"))

    @app.get("/privacy")
    def privacy():
        owned = store.list(current_owner())
        return render_template("privacy.html", retention_days=retention, saved_count=len(owned), ai_enabled=explainer is not None)

    @app.get("/model")
    def model_insights():
        return render_template("model.html", insights=build_insights(load_metrics(app.config["METRICS_PATH"])))

    @app.get("/healthz")
    def healthz():
        return {
            "status": "ok",
            "conditions": len(model.conditions),
            "symptoms": len(model.symptoms),
            "model_version": model.version,
            "uptime_seconds": round(time.monotonic() - started, 1),
        }

    # ---------- error pages ----------
    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(413)
    def client_error(error):
        return render_template("error.html", error=error), error.code

    @app.errorhandler(500)
    def server_error(error):
        return render_template("error.html", error=error), 500

    return app


if __name__ == "__main__":
    create_app().run(debug=os.environ.get("FLASK_DEBUG") == "1")
