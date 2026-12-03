# HealthTrack AI - production-style container (no secrets baked in).
# Build:  docker build -t healthtrack-ai .
# Run:    docker run --rm -p 8080:8080 -e SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')" healthtrack-ai
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Unprivileged user that owns only the folders the app writes to.
RUN useradd --create-home --uid 10001 appuser

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY healthtrack/ healthtrack/
COPY scripts/ scripts/
COPY data/ data/
COPY models/metrics.json models/metrics.json

RUN mkdir -p instance && chown -R appuser:appuser instance models
USER appuser

# Train at build time so the first request is fast and the image is self-contained.
RUN python -m healthtrack.ml.training

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"

# One worker on purpose: the rate limiter and (if SECRET_KEY is unset) the session key live
# in process memory, so several workers would not share them. Threads handle concurrency.
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--threads", "4", "healthtrack.app:create_app()"]
