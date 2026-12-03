PYTHON ?= .venv/bin/python
PORT ?= 5050

.PHONY: help install install-dev data train run test load docker-build docker-run

help:  ## List the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

install:  ## Create .venv and install requirements
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

install-dev:  ## Also install the development-only test tools (hypothesis)
	$(PYTHON) -m pip install -r requirements-dev.txt

load:  ## Short load test against a running server (PORT=5050)
	$(PYTHON) scripts/load_test_api.py --url http://127.0.0.1:$(PORT)

data:  ## Regenerate the synthetic dataset (data/symptom_data.csv)
	$(PYTHON) scripts/generate_dataset.py

train:  ## Train, compare models and write models/metrics.json
	$(PYTHON) -m healthtrack.ml.training

run:  ## Start the dev server on port 5050 (override with PORT=...)
	$(PYTHON) -m flask --app "healthtrack.app:create_app" run --port $(PORT)

test:  ## Run the test suite
	$(PYTHON) -m pytest -q

docker-build:  ## Build the container image
	docker build -t healthtrack-ai .

docker-run:  ## Run the image on http://127.0.0.1:8080 with a fresh SECRET_KEY
	docker run --rm -p 8080:8080 -e SECRET_KEY="$$($(PYTHON) -c 'import secrets; print(secrets.token_hex(32))')" healthtrack-ai
