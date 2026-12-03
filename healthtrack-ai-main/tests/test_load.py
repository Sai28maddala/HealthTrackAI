import importlib.util
import threading
from pathlib import Path

import pytest
from werkzeug.serving import make_server

from healthtrack.app import create_app

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "load_test_api.py"
spec = importlib.util.spec_from_file_location("load_test_api", SCRIPT)
load_test_api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load_test_api)


@pytest.fixture
def server(trained, tmp_path):
    """A real HTTP server on a free port; yields a function that starts it with given settings."""
    started = []

    def start(**config):
        app = create_app({
            "TESTING": True, "MODEL_PATH": str(trained["model_path"]), "METRICS_PATH": str(trained["metrics_path"]),
            "DB_PATH": str(tmp_path / "load.db"), **config,
        })
        srv = make_server("127.0.0.1", 0, app, threaded=True)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return f"http://127.0.0.1:{srv.server_port}"

    yield start
    for srv in started:
        srv.shutdown()


def test_the_api_serves_a_burst_of_concurrent_requests_without_errors(server):
    url = server(API_RATE_LIMIT=10_000)
    summary = load_test_api.run_load(url, requests=120, concurrency=8)
    assert summary["statuses"] == {200: 120}
    assert summary["p95_ms"] < 2000 and summary["requests_per_second"] > 5


def test_the_rate_limiter_allows_exactly_its_quota_under_concurrency(server):
    url = server(API_RATE_LIMIT=10, API_RATE_WINDOW=60)
    summary = load_test_api.run_load(url, requests=60, concurrency=12)
    assert summary["statuses"] == {200: 10, 429: 50}  # thread-safe: never 11, never 9
    assert 0 not in summary["statuses"] and not any(s >= 500 for s in summary["statuses"])


def test_unreachable_server_is_reported_as_status_zero_not_a_crash():
    summary = load_test_api.run_load("http://127.0.0.1:9", requests=3, concurrency=1, timeout=1)
    assert summary["statuses"] == {0: 3}
