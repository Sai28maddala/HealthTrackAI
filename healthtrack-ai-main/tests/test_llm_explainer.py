from types import SimpleNamespace

import pytest

from healthtrack.llm_explainer import MODEL, LLMExplainer, build_prompt, create_explainer, mentions_other_conditions
from healthtrack.service import run_check

GOOD = "Your symptoms most closely match Influenza in this demo. This is not a diagnosis; please talk to a healthcare provider."


class FakeClient:
    """Stands in for anthropic.Anthropic: records the request, returns or raises what it is given."""

    def __init__(self, text=GOOD, stop_reason="end_turn", error=None):
        self.calls = []
        self._text, self._stop, self._error = text, stop_reason, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self._text)]
        return SimpleNamespace(stop_reason=self._stop, content=content)


@pytest.fixture
def flu(model):
    return run_check("fever, body aches, chills, toothache", model)


def explainer(model, **fake):
    client = FakeClient(**fake)
    return LLMExplainer(client, model.conditions), client


# ---------- switched on only by the environment ----------
def test_disabled_without_api_key(model):
    assert create_explainer(model.conditions, env={}) is None
    assert create_explainer(model.conditions, env={"ANTHROPIC_API_KEY": ""}) is None


def test_enabled_with_api_key_uses_short_timeout_and_no_retries(model):
    built = create_explainer(model.conditions, env={"ANTHROPIC_API_KEY": "test-key-not-real"})
    assert isinstance(built, LLMExplainer)
    assert built._client.timeout == 20.0 and built._client.max_retries == 0  # constructing makes no network call


# ---------- what is sent ----------
def test_prompt_contains_only_symptoms_and_model_output(flu):
    prompt = build_prompt(flu)
    assert "fever, body aches, chills" in prompt
    assert "Influenza" in prompt and "%" in prompt
    assert "toothache" not in prompt  # unrecognised free text is never sent


def test_prompt_includes_red_flag_alerts(model):
    prompt = build_prompt(run_check("chest pain, shortness of breath", model))
    assert "Urgent alerts:" in prompt


def test_request_uses_the_documented_model_and_settings(model, flu):
    exp, client = explainer(model)
    exp.summarize(flu)
    [call] = client.calls
    assert call["model"] == MODEL
    assert call["output_config"] == {"effort": "low"}
    assert call["fallbacks"] == "default"
    assert "never suggest any other condition" in call["system"]
    assert call["messages"] == [{"role": "user", "content": build_prompt(flu)}]


# ---------- what comes back ----------
def test_returns_the_text_and_ignores_thinking_blocks(model, flu):
    exp, _ = explainer(model)
    assert exp.summarize(flu) == GOOD


@pytest.mark.parametrize("error", [TimeoutError("slow"), ConnectionError("offline"), RuntimeError("api error")])
def test_any_failure_falls_back_to_none(model, flu, error):
    exp, _ = explainer(model, error=error)
    assert exp.summarize(flu) is None


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_refused_or_truncated_answers_are_dropped(model, flu, stop_reason):
    exp, _ = explainer(model, stop_reason=stop_reason)
    assert exp.summarize(flu) is None


def test_summary_naming_a_condition_outside_the_result_is_discarded(model, flu):
    exp, _ = explainer(model, text="This could be Influenza, but it might also be Migraine.")
    assert exp.summarize(flu) is None


def test_no_call_is_made_when_there_is_no_prediction(model):
    exp, client = explainer(model)
    assert exp.summarize(run_check("toothache", model)) is None
    assert client.calls == []


@pytest.mark.parametrize(
    "text, expected",
    [("Influenza fits best.", False), ("Maybe COVID-19 too.", True), ("influenza or common cold", True), ("", False)],
)
def test_mentions_other_conditions(model, text, expected):
    assert mentions_other_conditions(text, ["Influenza"], model.conditions) is expected
