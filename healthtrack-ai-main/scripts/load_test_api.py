"""A short load test for POST /api/predict, using only the standard library.

    python scripts/load_test_api.py --url http://127.0.0.1:5050 --requests 300 --concurrency 10

Prints the status codes seen and latency percentiles. Note the API rate-limits each client IP
(30 requests a minute by default), so against a default server most requests will be 429: that
is the limiter working, and the test reports it separately from errors.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

PAYLOAD = {"symptoms": ["fever", "cough"], "severity": "mild"}


def _one(url: str, timeout: float) -> tuple[int, float]:
    request = urllib.request.Request(
        url.rstrip("/") + "/api/predict", data=json.dumps(PAYLOAD).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
            status = response.status
    except urllib.error.HTTPError as error:  # 4xx / 5xx still tell us something
        status = error.code
    except (urllib.error.URLError, TimeoutError, OSError):
        status = 0  # connection problem or timeout
    return status, (time.perf_counter() - started) * 1000


def run_load(url: str, requests: int = 200, concurrency: int = 8, timeout: float = 10.0) -> dict:
    """Send `requests` predictions with `concurrency` threads and summarise what happened."""
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda _: _one(url, timeout), range(requests)))
    seconds = time.perf_counter() - started
    latencies = sorted(ms for _, ms in results)
    percentile = lambda q: latencies[min(len(latencies) - 1, int(q * len(latencies)))]  # noqa: E731
    return {
        "requests": requests,
        "concurrency": concurrency,
        "statuses": dict(sorted(Counter(status for status, _ in results).items())),
        "seconds": round(seconds, 3),
        "requests_per_second": round(requests / seconds, 1) if seconds else 0.0,
        "p50_ms": round(statistics.median(latencies), 1),
        "p95_ms": round(percentile(0.95), 1),
        "max_ms": round(latencies[-1], 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:5050")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    summary = run_load(args.url, args.requests, args.concurrency)
    for key, value in summary.items():
        print(f"{key:<22}{value}")
    server_errors = sum(n for status, n in summary["statuses"].items() if status == 0 or status >= 500)
    return 1 if server_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
