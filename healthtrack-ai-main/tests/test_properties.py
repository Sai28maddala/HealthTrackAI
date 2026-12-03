"""Property-based tests: instead of hand-picked examples, hypothesis generates many inputs.

Skipped when hypothesis is not installed (it is a dev-only dependency: requirements-dev.txt).
"""

import json
import string

import numpy as np
import pytest

pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from healthtrack.context import AGE_BANDS, DURATION_UNITS, ONSETS, parse_context  # noqa: E402
from healthtrack.diary import clean_episode  # noqa: E402
from healthtrack.fhir import to_fhir_bundle, validate_bundle  # noqa: E402
from healthtrack.interpret import interpret  # noqa: E402
from healthtrack.ml.calibration import temper  # noqa: E402
from healthtrack.ml.model import Prediction  # noqa: E402
from healthtrack.referrals import URGENCY_ORDER, raise_urgency, recommend  # noqa: E402
from healthtrack.saved_results import FORMULA_PREFIXES, clean_query, csv_safe  # noqa: E402
from healthtrack.service import rule_level, run_check  # noqa: E402
from healthtrack.storage import SavedResult  # noqa: E402
from healthtrack.symptoms import SymptomInputError, normalize, parse_symptoms, split_input  # noqa: E402

FAST = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
THOROUGH = settings(max_examples=400, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
rank = URGENCY_ORDER.index

# Anything a user (or an attacker) could type: any unicode, control characters, very long text.
anything = st.text(max_size=700)


# ---------- the parsers never crash ----------
@FAST
@given(anything)
def test_split_input_only_ever_raises_symptom_input_error(text):
    try:
        terms = split_input(text)
    except SymptomInputError:
        return
    assert terms and len(terms) == len(set(terms))
    assert all(t == normalize(t) and t[0].isalpha() for t in terms)


@FAST
@given(text=anything)
def test_interpret_only_ever_raises_symptom_input_error(text, model):
    try:
        reading = interpret(text, model.vocabulary)
    except SymptomInputError:
        return
    resolved = reading.resolve()
    assert not set(resolved.negated) & set(resolved.positives)  # never both present and absent
    assert set(resolved.positives) | set(resolved.negated) <= model.vocabulary  # nothing invented
    assert all(s in model.vocabulary for s in resolved.positives)


@FAST
@given(text=anything)
def test_parse_symptoms_partitions_terms_into_known_and_unknown(text, model):
    try:
        parsed = parse_symptoms(text, model.vocabulary)
    except SymptomInputError:
        return
    assert all(t in model.vocabulary for t in parsed.known)
    assert all(t not in model.vocabulary for t in parsed.unknown)


@FAST
@given(st.dictionaries(st.sampled_from(["duration_value", "duration_unit", "onset", "severity_score", "age_band", "x"]),
                       st.one_of(st.none(), st.text(max_size=20), st.integers(-10, 10**6), st.booleans(), st.lists(st.integers(), max_size=2))))
def test_parse_context_only_ever_raises_symptom_input_error(values):
    try:
        context = parse_context(values)
    except SymptomInputError:
        return
    assert context.onset in (None, *ONSETS) and context.age_band in (None, *AGE_BANDS)
    assert context.severity_score is None or 1 <= context.severity_score <= 10
    assert context.duration_unit is None or context.duration_unit in DURATION_UNITS
    assert (context.duration_value is None) == (context.duration_unit is None)


@FAST
@given(anything)
def test_episode_and_filter_cleaners_never_crash(text):
    try:
        name = clean_episode(text)
    except SymptomInputError:
        name = None
    assert name is None or (name == name.strip() and "  " not in name and len(name) <= 40)
    assert len(clean_query(text)) <= 100


@FAST
@given(anything)
def test_csv_safe_output_never_starts_with_a_formula_character(text):
    assert not csv_safe(text).startswith(FORMULA_PREFIXES) or text.startswith("'")


# ---------- care level never decreases as inputs are added ----------
severities = st.sampled_from([None, "mild", "moderate", "severe"])
contexts = st.fixed_dictionaries({}, optional={
    "onset": st.sampled_from(["", "sudden", "gradual"]), "severity_score": st.integers(1, 10),
    "duration_value": st.integers(1, 40), "duration_unit": st.sampled_from(["hours", "days"]),
    "age_band": st.sampled_from(["", *AGE_BANDS]),
})


def symptom_sets(model, max_size=7):
    return st.lists(st.sampled_from(sorted(model.vocabulary)), min_size=1, max_size=max_size, unique=True)


@THOROUGH
@given(data=st.data(), severity=severities, details=contexts)
def test_rule_level_never_decreases_when_symptoms_are_added(data, severity, details, model):
    base = data.draw(symptom_sets(model))
    extra = data.draw(symptom_sets(model))
    context = parse_context(details)
    assert rank(rule_level(list(dict.fromkeys(base + extra)), severity, context)) >= rank(rule_level(base, severity, context))


@THOROUGH
@given(data=st.data(), severity=severities, first=contexts, second=contexts)
def test_rule_level_never_decreases_when_details_are_added(data, severity, first, second, model):
    symptoms = data.draw(symptom_sets(model))
    added = {k: v for k, v in second.items() if k not in first}  # only fields that were blank before
    merged = {**first, **added}
    assert rank(rule_level(symptoms, severity, parse_context(merged))) >= rank(rule_level(symptoms, severity, parse_context(first)))


@THOROUGH
@given(data=st.data(), severity=severities, details=contexts)
def test_the_apps_care_level_follows_the_rules_whenever_a_condition_is_suggested(data, severity, details, model):
    symptoms = data.draw(symptom_sets(model))
    result = run_check(", ".join(symptoms), model, severity=severity, context=parse_context(details))
    assume(result.ok)
    assert result.urgency == rule_level(result.known, result.severity, result.context)
    assert rank(result.urgency) >= rank(result.referral.urgency)


@THOROUGH
@given(data=st.data(), severity=severities, details=contexts)
def test_a_case_that_could_not_be_assessed_is_never_less_urgent_than_the_rules_say_or_self_care(data, severity, details, model):
    symptoms = data.draw(symptom_sets(model, max_size=10))
    result = run_check(", ".join(symptoms), model, severity=severity, context=parse_context(details))
    assume(not result.ok)
    assert rank(result.urgency) >= max(rank("routine"), rank(rule_level(result.known, result.severity, result.context)))


@THOROUGH
@given(data=st.data(), severity=severities)
def test_adding_symptoms_never_lowers_urgency_for_assessable_cases(data, severity, model):
    base, extra = data.draw(symptom_sets(model)), data.draw(symptom_sets(model))
    before = run_check(", ".join(base), model, severity=severity)
    after = run_check(", ".join(dict.fromkeys(base + extra)), model, severity=severity)
    assume(before.ok and after.ok)  # see the documented exception below
    assert rank(after.urgency) >= rank(before.urgency)


def test_documented_exception_the_unusual_combination_guard_is_not_monotonic(model):
    """Found by hypothesis. 'Could not assess' is a floor of "see a doctor", but the guard is a statistical
    heuristic, so adding a symptom can make a case assessable again and, for a user who said Mild, self-care.
    The rule-based level itself never fell; only the floor for unassessed cases did. See the README."""
    smaller = run_check("back pain, blurred vision, body aches", model, severity="mild")
    larger = run_check("back pain, blurred vision, body aches, abdominal pain", model, severity="mild")
    assert not smaller.ok and "unusual" in smaller.message and smaller.urgency == "routine"
    assert larger.ok and larger.urgency == "watch"
    assert rule_level(smaller.known, "mild", smaller.context) == rule_level(larger.known, "mild", larger.context) == "watch"


def test_regression_found_by_hypothesis_an_unusual_combination_keeps_the_severity_level(model):
    # A lone severe symptom is "urgent". Piling on odd symptoms made the combination "unusual" and the
    # case dropped to "see a doctor", because the no-prediction path ignored severity.
    result = run_check("chest pain, nosebleed, itching, loss of smell", model)
    assert not result.ok and "unusual" in result.message
    assert result.urgency == "soon"
    assert run_check("high fever, nosebleed, itching, loss of smell", model, severity="severe").urgency in ("soon", "emergency")


@pytest.mark.parametrize("severity", [None, "mild", "moderate", "severe"])
@pytest.mark.parametrize("urgent", [False, True])
@pytest.mark.parametrize("condition", ["Influenza", "Migraine", "Asthma"])
def test_raise_urgency_never_lowers_for_any_starting_point_and_target(condition, urgent, severity):
    ref = recommend(condition, ["cough"], severity, urgent)
    for target in URGENCY_ORDER:
        raised = raise_urgency(ref, target)
        assert rank(raised.urgency) == max(rank(ref.urgency), rank(target))  # exactly the max, never lower


# ---------- calibration ----------
@FAST
@given(st.lists(st.floats(0.001, 1.0), min_size=2, max_size=15), st.floats(0.25, 8.0))
def test_temperature_scaling_keeps_the_ranking_and_sums_to_one(weights, temperature):
    p = np.array(weights) / sum(weights)
    scaled = temper(p, temperature)
    assert scaled.sum() == pytest.approx(1.0)
    assert (scaled >= 0).all()
    order_before = np.argsort(p, kind="stable")
    assert (np.diff(scaled[order_before]) >= -1e-12).all()  # sorted the same way: ranking preserved


# ---------- export ----------
safe_text = st.text(alphabet=string.ascii_letters + " -'", min_size=1, max_size=30)


@FAST
@given(st.lists(safe_text, min_size=1, max_size=6, unique=True), st.lists(safe_text, min_size=1, max_size=4, unique=True),
       st.floats(0, 1))
def test_every_fhir_bundle_conforms_and_survives_a_json_round_trip(symptoms, conditions, score):
    result = SavedResult(1, "2026-12-01T10:00:00+00:00", symptoms, [Prediction(c, score) for c in conditions], None)
    bundle = to_fhir_bundle(result)
    assert validate_bundle(bundle) == []
    assert json.loads(json.dumps(bundle)) == bundle
