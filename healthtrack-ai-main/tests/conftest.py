"""Shared fixtures. The model is trained once per session into a temp dir."""

import pytest

from healthtrack.ml.model import SymptomModel
from healthtrack.ml.training import train_and_evaluate


@pytest.fixture(autouse=True)
def no_llm_key(monkeypatch):
    # Tests must never call a real LLM: without the key create_app builds no client.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    model_path, metrics_path = out / "model.joblib", out / "metrics.json"
    report = train_and_evaluate(model_path=model_path, metrics_path=metrics_path)
    return {"model_path": model_path, "metrics_path": metrics_path, "report": report}


@pytest.fixture(scope="session")
def model(trained):
    return SymptomModel.load(trained["model_path"])


@pytest.fixture(scope="session", autouse=True)
def committed_metrics_are_never_modified():
    """models/metrics.json is a committed report: a test that retrains with default paths would overwrite it."""
    from healthtrack.ml.training import DEFAULT_METRICS_PATH

    before = DEFAULT_METRICS_PATH.read_bytes()
    yield
    assert DEFAULT_METRICS_PATH.read_bytes() == before, "a test overwrote models/metrics.json: pass metrics_path=tmp_path"
