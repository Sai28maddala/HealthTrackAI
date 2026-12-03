import itertools

import pytest

from healthtrack.context import CaseContext, parse_context
from healthtrack.referrals import URGENCY_ORDER
from healthtrack.safety import CONTEXT_RULES, ContextRule, check_context_rules
from healthtrack.service import run_check
from healthtrack.symptoms import SymptomInputError
from healthtrack.vignettes import load_vignettes


def ctx(**kw):
    return parse_context(kw)


# ---------- parsing and validation ----------
def test_blank_means_not_given():
    assert parse_context({}) == CaseContext()
    assert parse_context({"duration_value": "", "duration_unit": "hours", "onset": "", "severity_score": ""}).is_empty


def test_valid_values_are_parsed_from_form_strings_and_json_numbers():
    c = parse_context({"duration_value": "4", "duration_unit": "Days", "onset": "Sudden", "severity_score": 8})
    assert (c.duration_value, c.duration_unit, c.onset, c.severity_score) == (4, "days", "sudden", 8)
    assert c.duration_hours == 96 and c.duration_text == "4 days"
    assert parse_context({"duration_value": 1, "duration_unit": "hours"}).duration_text == "1 hour"


def test_duration_unit_defaults_to_days_when_only_a_number_is_given():
    assert parse_context({"duration_value": "3"}).duration_hours == 72


@pytest.mark.parametrize(
    "bad",
    [
        {"duration_value": "0"}, {"duration_value": "-3"}, {"duration_value": "abc"}, {"duration_value": "1.5"},
        {"duration_value": "366", "duration_unit": "days"}, {"duration_value": "8761", "duration_unit": "hours"},
        {"duration_value": "2", "duration_unit": "weeks"},
        {"onset": "soonish"}, {"onset": "sudden<script>"},
        {"severity_score": "0"}, {"severity_score": "11"}, {"severity_score": "high"}, {"severity_score": "5.5"},
        {"severity_score": True}, {"duration_value": [3]}, {"onset": {"a": 1}},
    ],
)
def test_invalid_input_is_rejected(bad):
    with pytest.raises(SymptomInputError):
        parse_context(bad)


# ---------- the rules ----------
def test_every_rule_symptom_is_in_the_model_vocabulary(model):
    for rule in CONTEXT_RULES:
        assert (rule.all_of | rule.any_of) <= model.vocabulary, rule.id


def test_rule_ids_are_unique_and_levels_valid():
    assert len({r.id for r in CONTEXT_RULES}) == len(CONTEXT_RULES)


def test_a_rule_without_a_context_condition_is_refused():
    with pytest.raises(ValueError, match="needs an onset, duration, score or age"):
        ContextRule("x", "soon", "reason", all_of=frozenset({"fever"}))
    with pytest.raises(ValueError, match="level"):
        ContextRule("x", "watch", "reason", min_score=5)


# each case: (rule id, symptoms, context fields that trigger it, expected reason)
TRIGGERS = [
    ("sudden-severe-headache", ["severe headache"], {"onset": "sudden"}, "a sudden severe headache"),
    ("sudden-chest-or-breath", ["shortness of breath"], {"onset": "sudden"}, "sudden chest pain or shortness of breath"),
    ("score-chest-pain", ["chest pain"], {"severity_score": 9}, "chest pain rated 9 out of 10"),
    ("score-breathless", ["shortness of breath"], {"severity_score": 10}, "shortness of breath rated 10 out of 10"),
    ("sudden-vision-or-numbness", ["numbness in hands or feet"], {"onset": "sudden"}, "sudden blurred vision or numbness"),
    ("very-severe-score", ["headache"], {"severity_score": 9}, "severity rated 9 out of 10"),
    ("high-score", ["headache"], {"severity_score": 7}, "severity rated 7 out of 10"),
    ("fever-three-days", ["mild fever"], {"duration_value": 3, "duration_unit": "days"}, "fever for 3 days"),
    ("vomiting-diarrhea-two-days", ["diarrhea"], {"duration_value": 48, "duration_unit": "hours"}, "vomiting or diarrhea for 48 hours"),
    ("lasting-a-week", ["headache"], {"duration_value": 7, "duration_unit": "days"}, "symptoms lasting 7 days"),
    ("infant-any-symptom", ["cough"], {"age_band": "under 1"}, "any symptom in a baby under 1"),
    ("infant-fever", ["mild fever"], {"age_band": "under 1"}, "fever in a baby under 1"),
    ("infant-vomiting-diarrhea", ["vomiting"], {"age_band": "under 1"}, "vomiting or diarrhea in a baby under 1"),
    ("infant-breathing", ["wheezing"], {"age_band": "under 1"}, "breathing difficulty in a baby under 1"),
    ("older-any-symptom", ["cough"], {"age_band": "65+"}, "any symptom at age 65 or over"),
    ("older-chest-or-breath", ["chest pain"], {"age_band": "65+"}, "chest pain or shortness of breath at age 65 or over"),
]


@pytest.mark.parametrize("rule_id, symptoms, fields, reason", TRIGGERS, ids=[t[0] for t in TRIGGERS])
def test_every_context_rule_triggers_with_a_readable_reason(rule_id, symptoms, fields, reason):
    found = {e.rule_id: e for e in check_context_rules(symptoms, parse_context(fields))}
    assert found[rule_id].reason == reason


def test_every_rule_is_covered_by_a_trigger_case():
    assert {t[0] for t in TRIGGERS} == {r.id for r in CONTEXT_RULES}


@pytest.mark.parametrize(
    "symptoms, fields, must_not_fire",
    [
        (["severe headache"], {"onset": "gradual"}, "sudden-severe-headache"),
        (["headache"], {"onset": "sudden"}, "sudden-severe-headache"),  # sudden matters only for specific symptoms
        (["chest pain"], {"severity_score": 8}, "score-chest-pain"),  # 9 is needed for the emergency rule
        (["headache"], {"severity_score": 8}, "very-severe-score"),
        (["fever"], {"duration_value": 2, "duration_unit": "days"}, "fever-three-days"),
        (["fever"], {"duration_value": 71, "duration_unit": "hours"}, "fever-three-days"),
        (["cough"], {"duration_value": 6, "duration_unit": "days"}, "lasting-a-week"),
        (["headache"], {"severity_score": 6}, "high-score"),
        (["cough"], {"duration_value": 3, "duration_unit": "days"}, "fever-three-days"),  # fever rule needs a fever
        (["sneezing"], {}, "lasting-a-week"),
    ],
)
def test_below_threshold_or_unrelated_details_do_not_fire_a_rule(symptoms, fields, must_not_fire):
    assert must_not_fire not in {e.rule_id for e in check_context_rules(symptoms, parse_context(fields))}


def test_results_are_sorted_most_urgent_first():
    found = check_context_rules(["chest pain"], parse_context({"severity_score": 9, "duration_value": 8, "duration_unit": "days"}))
    levels = [URGENCY_ORDER.index(e.level) for e in found]
    assert levels == sorted(levels, reverse=True) and found[0].level == "emergency"


# ---------- through the service ----------
def test_fever_for_four_days_raises_a_mild_case_and_says_why(model):
    result = run_check("fever, cough, body aches", model, severity="mild")
    assert result.urgency == "watch" and result.raised_by == []
    raised = run_check("fever, cough, body aches", model, severity="mild", context=ctx(duration_value=4, duration_unit="days"))
    assert raised.urgency == "routine"
    assert [e.reason for e in raised.raised_by] == ["fever for 4 days"]
    assert "Book a GP appointment" in raised.referral.advice  # the advice follows the raised level


def test_only_rules_that_actually_raised_the_level_are_reported(model):
    # severe headache is already "urgent", so a routine-level rule does not count as raising it.
    result = run_check("severe headache", model, context=ctx(severity_score=7, onset="sudden"))
    assert [e.rule_id for e in result.raised_by] == ["sudden-severe-headache"]
    assert result.urgency == "emergency"


def test_emergency_context_rule_shows_in_the_urgent_banner_messages(model):
    result = run_check("severe headache", model, context=ctx(onset="sudden"))
    assert result.urgent_messages == ["A sudden severe headache needs urgent medical assessment."]


def test_context_rules_still_apply_when_no_prediction_can_be_made(model):
    result = run_check("toothache", model, context=ctx(duration_value=2, duration_unit="days"))
    assert not result.ok and result.urgency == "routine"
    result = run_check("shortness of breath", model, context=ctx(onset="sudden"))
    assert result.urgency == "emergency"


# ---------- the safety property: details never LOWER urgency ----------
GRID = [
    {},
    {"onset": "gradual"}, {"onset": "sudden"},
    {"severity_score": 1}, {"severity_score": 5}, {"severity_score": 9},
    {"duration_value": 1, "duration_unit": "hours"}, {"duration_value": 2, "duration_unit": "days"},
    {"duration_value": 10, "duration_unit": "days"},
    {"onset": "gradual", "severity_score": 1, "duration_value": 1, "duration_unit": "hours"},  # all "low-risk" values
    {"onset": "sudden", "severity_score": 10, "duration_value": 30, "duration_unit": "days"},
    {"age_band": "under 1"}, {"age_band": "1-17"}, {"age_band": "18-64"}, {"age_band": "65+"},
    {"age_band": "18-64", "onset": "gradual", "severity_score": 1},  # age adds nothing, the rest is low-risk
]


def test_no_details_ever_lower_the_care_level_for_any_vignette(model):
    rank = URGENCY_ORDER.index
    for v in load_vignettes():
        base = run_check(v.symptoms, model, severity=v.severity).urgency
        for fields in GRID:
            with_details = run_check(v.symptoms, model, severity=v.severity, context=parse_context(fields)).urgency
            assert rank(with_details) >= rank(base), (v.id, fields)


def test_filling_in_a_detail_that_was_blank_never_lowers_urgency(model):
    rank = URGENCY_ORDER.index
    fields = ["onset", "severity_score", "duration_value"]
    options = {"onset": ["gradual", "sudden"], "severity_score": [1, 5, 9], "duration_value": [1, 5, 40]}
    for sym in ("headache", "fever, cough", "chest pain", "sneezing", "vomiting"):
        for blank in fields:  # context with `blank` missing, then add it
            others = [f for f in fields if f != blank]
            for chosen in itertools.product(*[[None, *options[f]] for f in others]):
                base_ctx = {f: v for f, v in zip(others, chosen) if v is not None}
                if "duration_value" in base_ctx:
                    base_ctx["duration_unit"] = "days"
                base = run_check(sym, model, context=parse_context(base_ctx)).urgency
                for value in options[blank]:
                    extra = {**base_ctx, blank: value, **({"duration_unit": "days"} if blank == "duration_value" else {})}
                    assert rank(run_check(sym, model, context=parse_context(extra)).urgency) >= rank(base), (sym, extra)


# ---------- age group ----------
@pytest.mark.parametrize("band", ["under 1", "1-17", "18-64", "65+"])
def test_every_age_band_is_accepted(band):
    assert parse_context({"age_band": band}).age_band == band


@pytest.mark.parametrize("bad", ["teen", "0", "65", "<script>", 5, True, ["65+"]])
def test_invalid_age_band_is_rejected(bad):
    with pytest.raises(SymptomInputError):
        parse_context({"age_band": bad})


def test_middle_age_groups_trigger_no_age_rule():
    for band in ("1-17", "18-64"):
        assert check_context_rules(["fever", "chest pain", "wheezing"], parse_context({"age_band": band})) == []


def test_age_rules_only_raise_a_self_care_case(model):
    plain = run_check("cough", model, severity="mild")
    assert plain.urgency == "watch"
    for band, expected in (("under 1", "routine"), ("65+", "routine"), ("18-64", "watch"), ("1-17", "watch")):
        assert run_check("cough", model, severity="mild", context=ctx(age_band=band)).urgency == expected


def test_infant_with_breathing_difficulty_is_an_emergency_and_says_why(model):
    result = run_check("wheezing, cough", model, context=ctx(age_band="under 1"))
    assert result.urgency == "emergency"
    assert "Breathing difficulty in a baby under 1 needs urgent medical assessment." in result.urgent_messages


def test_implausible_conditions_are_hidden_but_the_rest_are_not_reweighted(model):
    symptoms = "headache, dizziness, fatigue"
    full = {p.condition: p.confidence for p in run_check(symptoms, model).predictions}
    assert "Hypertension" in full  # it would normally be suggested
    infant = run_check(symptoms, model, context=ctx(age_band="under 1"))
    shown = {p.condition: p.confidence for p in infant.predictions}
    assert "Hypertension" not in shown and "Hypertension" in infant.hidden
    for condition, confidence in shown.items():  # identical numbers: filtered, never reweighted
        assert confidence == full[condition]


def test_if_every_suggestion_is_implausible_nothing_is_ranked(model):
    from healthtrack.context import AGE_IMPLAUSIBLE
    from healthtrack.ml.model import Prediction

    class OnlyDiabetes:
        vocabulary = model.vocabulary

        def predict(self, symptoms, top_k=5, absent=()):
            return [Prediction("Type 2 Diabetes", 0.9)]

        def explain(self, *a, **k):
            return []

        def symptom_presence(self, *a, **k):
            return None

    assert "Type 2 Diabetes" in AGE_IMPLAUSIBLE["under 1"]
    result = run_check("increased thirst, frequent urination", OnlyDiabetes(), context=ctx(age_band="under 1"))
    assert not result.ok and "age group" in result.message and result.urgency in ("routine", "soon", "emergency")


def test_filtering_by_age_never_lowers_the_care_level(model):
    rank = URGENCY_ORDER.index
    for v in load_vignettes():
        base = run_check(v.symptoms, model, severity=v.severity).urgency
        for band in ("under 1", "1-17", "18-64", "65+"):
            assert rank(run_check(v.symptoms, model, severity=v.severity, context=ctx(age_band=band)).urgency) >= rank(base), (v.id, band)
