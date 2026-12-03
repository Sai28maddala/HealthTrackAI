"""JSON API: POST /api/predict.

It reuses service.run_check, so validation, red flags, prediction, explanations
and follow-up questions behave exactly as on the web pages.

CSRF: the browser form token is not required here. Instead the endpoint only
accepts Content-Type: application/json, which a cross-site page cannot send
without a CORS preflight (and this app sends no CORS headers), and it neither
reads the session cookie nor changes any data.
"""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, Response, jsonify, request

from healthtrack.context import parse_context
from healthtrack.events import log_check, log_event
from healthtrack.ml.model import SymptomModel
from healthtrack.ratelimit import RateLimiter
from healthtrack.safety import URGENT_ADVICE
from healthtrack.service import CheckResult, SymptomInputError, run_check

OPENAPI_PATH = Path(__file__).with_name("openapi.json")
DISCLAIMER = "Demo trained on synthetic data. Not medical advice or a diagnosis."


def error(status: int, code: str, message: str, **extra):
    return jsonify({"error": code, "message": message, **extra}), status


def symptoms_from_body(body: object) -> str:
    """Accept {"symptoms": ["fever", "cough"]} or {"symptoms": "fever, cough"} and return the raw text."""
    if not isinstance(body, dict) or "symptoms" not in body:
        raise SymptomInputError('Send a JSON object with a "symptoms" field.')
    symptoms = body["symptoms"]
    if isinstance(symptoms, str):
        return symptoms
    if isinstance(symptoms, list) and all(isinstance(s, str) for s in symptoms):
        return ", ".join(symptoms)
    raise SymptomInputError('"symptoms" must be a string or a list of strings.')


def severity_from_body(body: object) -> str | None:
    """Optional "severity": "mild" | "moderate" | "severe" (validated by run_check)."""
    severity = body.get("severity") if isinstance(body, dict) else None
    if severity is not None and not isinstance(severity, str):
        raise SymptomInputError('"severity" must be a string.')
    return severity


def result_to_json(result: CheckResult) -> dict:
    payload = {
        "symptoms": {"recognised": result.known, "unrecognised": result.unknown},
        "alerts": [{"id": alert.id, "message": alert.message} for alert in result.alerts],
        "disclaimer": DISCLAIMER,
    }
    if result.alerts:
        payload["urgent_advice"] = URGENT_ADVICE
    if result.ok:
        payload["predictions"] = [
            {"condition": p.condition, "confidence": round(p.confidence, 4), "reasons": result.reasons.get(p.condition, [])}
            for p in result.predictions
        ]
        payload["follow_up_questions"] = [f.symptom for f in result.followups]
    if result.referral:
        ref = result.referral
        payload["referral"] = {
            "condition": ref.condition,
            "specialist": ref.specialist.title,
            "urgency": ref.urgency,
            "severity": ref.severity,
            "advice": ref.advice,
        }
    if result.raised_by:
        payload["raised_because"] = [e.reason for e in result.raised_by]
    if result.hidden:
        payload["hidden_for_age"] = result.hidden
    payload["care_level"] = result.urgency
    return payload


def create_api_blueprint(model: SymptomModel, limiter: RateLimiter) -> Blueprint:
    api = Blueprint("api", __name__, url_prefix="/api")

    @api.before_request
    def rate_limit():
        client = request.remote_addr or "unknown"
        if not limiter.allow(client):
            response, status = error(429, "rate_limited", "Too many requests. Try again shortly.")
            response.headers["Retry-After"] = str(limiter.retry_after(client))
            return response, status
        return None

    @api.get("/openapi.json")
    def openapi():
        """The OpenAPI description of this API (healthtrack/openapi.json)."""
        return Response(OPENAPI_PATH.read_text(encoding="utf-8"), mimetype="application/json")

    @api.post("/predict")
    def predict():
        if not request.is_json:
            return error(415, "unsupported_media_type", "Send the request body as application/json.")
        try:
            body = request.get_json(silent=True)
            result = run_check(
                symptoms_from_body(body), model,
                severity=severity_from_body(body), context=parse_context(body),
            )
        except SymptomInputError as exc:
            log_event("api_predict", status=400)
            return error(400, "invalid_input", str(exc))
        log_check(result, "api")
        if not result.ok:
            log_event("api_predict", status=422)
            return error(422, "no_prediction", result.message or "No prediction could be made.", **result_to_json(result))
        log_event("api_predict", status=200)
        return jsonify(result_to_json(result)), 200

    @api.errorhandler(413)
    def too_large(_):
        return error(413, "too_large", "Request body is too large.")

    return api
