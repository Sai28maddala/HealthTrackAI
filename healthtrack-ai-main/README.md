# HealthTrack AI – Patient Symptom Checker

HealthTrack AI is a small web application that lets users enter symptoms and view a ranked list of possible conditions, confidence scores, supporting reasons, and follow-up questions. It also displays urgent-care alerts for potentially dangerous symptom combinations. Results can be saved, exported, and accessed through a JSON API.

**This is a fictional demonstration built with synthetic data. It is not a medical tool and must not be used as medical advice or diagnosis.**

- **Technology:** Python 3.10+, Flask, scikit-learn, SQLite, pytest
- **External services:** Not required. The app runs locally. An optional AI-generated explanation is available when `ANTHROPIC_API_KEY` is configured.

## Quick start

```bash
git clone https://github.com/MADDALAGAYATHRI/healthtrack-ai.git
cd healthtrack-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m healthtrack.app        # http://127.0.0.1:5000
```

On macOS, port 5000 may already be used by AirPlay Receiver. In that case, run:

```bash
flask --app "healthtrack.app:create_app" run --port 5050
```

The model is trained automatically on the first launch if `models/symptom_model.joblib` is absent. To train it manually and view the evaluation:

```bash
python -m healthtrack.ml.training
```

Run the test suite with:

```bash
python -m pytest
```

For property-based tests, install the development requirements:

```bash
pip install -r requirements-dev.txt
```

## Make commands

The following shortcuts are available on macOS/Linux:

| Command | Purpose |
|---|---|
| `make install` | Create the virtual environment and install packages |
| `make data` | Rebuild the seeded synthetic dataset |
| `make train` | Train and compare models, then save metrics |
| `make run` | Start the development server on port 5050 (`PORT=8000` changes the port) |
| `make test` | Run all tests |
| `make install-dev` | Install development-only testing tools |
| `make load` | Run a short load test against `POST /api/predict` |
| `python scripts/evaluate_vignettes.py` | Evaluate the 55 written triage cases (`--details` shows each case) |
| `make docker-build` / `make docker-run` | Build and start the Docker container on port 8080 |

## Docker

```bash
docker build -t healthtrack-ai .
docker run --rm -p 8080:8080 \
  -e SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')" \
  healthtrack-ai
```

The container uses an unprivileged account. The model is trained during the image build, and secrets are supplied at runtime through environment variables.

## Continuous integration

`.github/workflows/tests.yml` installs the dependencies and runs pytest on Python 3.10 and 3.12 for every push and pull request.

## Configuration

All settings are optional environment variables:

| Variable | Description |
|---|---|
| `SECRET_KEY` | Signs session and CSRF data; a random key is generated if omitted |
| `DB_PATH`, `MODEL_PATH`, `METRICS_PATH` | Locations for saved results, the model, and training metrics |
| `RETENTION_DAYS` | Saved-result lifetime in days (default: 30; minimum: 1) |
| `ANTHROPIC_API_KEY` | Enables the optional AI-generated summary |
| `EVENT_LOG=0` | Disables structured event messages on stderr |
| `FLASK_DEBUG=1` | Enables Flask debug mode for development |

## Using the application

1. Enter symptoms separated by commas, select them from the list, or start with a sidebar example. Common expressions such as “tummy ache” and “throwing up” are mapped to recognised terms. The input can also include negations (for example, “no fever but chills”) and misspellings. Suggested corrections and negations are shown for confirmation before they are applied.
2. Select **Check symptoms** to see possible conditions ranked with confidence bars. Each result explains which entered symptoms contributed to the match.
3. When the leading conditions are close, select **Help narrow it down**. The app asks up to three yes/no questions and explains their purpose. Answers update the ranking: “Yes” adds the symptom, while “No” records its absence.
4. Choose the reported severity: mild, moderate, severe, or not sure. The **Who to see** section suggests a relevant type of doctor and an illustrative urgency level. Certain severe symptoms can raise the care level regardless of the selected option. Unknown severity does not qualify for self-care wording. Optional details such as duration, onset, a 1–10 severity score, and age group can increase caution but cannot lower the care level.
5. Dangerous combinations, such as chest pain with shortness of breath, trigger a prominent urgent-medical-help warning independently of the model's prediction.
6. If the entered symptoms do not reasonably match a known condition, the app explains that the combination is unusual and avoids producing a misleading ranking.
7. Use **Save result** or **Print or save as PDF** to keep a copy. Saved results can be filtered, viewed, deleted, and exported as CSV or JSON. Results may also be grouped into named diary episodes, which display a day-by-day symptom timeline. An illustrative FHIR-style JSON export is available. Saved records are private to the browser session and expire after 30 days by default. The `/privacy` page explains stored data and provides a **Delete all my data** action.
8. The `/model` page presents model comparisons, per-condition precision, recall and F1, a confusion matrix, calibration information, and the intended use and limitations.
9. If `ANTHROPIC_API_KEY` is configured, users can request a short AI-generated explanation. It is labelled clearly and does not make or change predictions.

## JSON API

The API contract is documented in `healthtrack/openapi.json` and is also available at `/api/openapi.json`. `GET /healthz` returns the model version and uptime.

`POST /api/predict` accepts either a symptom list or a comma-separated string. Optional fields include:

- `severity`: `mild`, `moderate`, or `severe`
- `duration_value` and `duration_unit`: `hours` or `days`
- `onset`: `sudden` or `gradual`
- `severity_score`: a value from 1 to 10

Example request:

```bash
curl -s -H 'Content-Type: application/json' \
  -d '{"symptoms": ["fever", "cough"]}' \
  http://127.0.0.1:5050/api/predict
```

The response includes recognised and unrecognised symptoms, ranked predictions and their reasons, follow-up questions, referral information, care level, alerts, and the demo disclaimer.

| Status | Meaning |
|---|---|
| `200` | Prediction completed; urgent alerts are included when applicable |
| `400` | Invalid JSON, missing or incorrectly typed fields, or invalid symptom/context values |
| `413` | Request body exceeds 16 KB |
| `415` | Request is not sent as `application/json` |
| `422` | Input is valid but no reliable prediction can be returned |
| `429` | More than 30 requests per minute from one IP; check `Retry-After` |

## Project structure

```text
healthtrack/
  app.py              Flask application factory, routes and security
  service.py          Shared workflow for parsing, safety checks and predictions
  symptoms.py         Symptom parsing, normalisation, synonyms and validation
  safety.py           Red-flag and context-based safety rules
  context.py          Validation of duration, onset, score and age
  interpret.py        Negation and typo handling with confirmation
  diary.py            Named episodes and symptom timeline
  fhir.py             Illustrative FHIR-shaped export
  events.py           Structured, redacted event logging
  openapi.json         JSON API specification
  referrals.py        Specialist and urgency recommendations
  followup.py         Adaptive yes/no questions
  insights.py         Data for the model insights page
  saved_results.py    Saved-result filtering and CSV/JSON export
  api.py              Prediction API routes
  ratelimit.py        Per-IP sliding-window rate limiter
  llm_explainer.py    Optional Anthropic summary
  storage.py          SQLite persistence, ownership and expiry
  privacy.py          Anonymous session identity and retention
  vignettes.py        Hand-written triage evaluation cases
  ml/
    model.py          Prediction, explanations, calibration and persistence
    calibration.py    Temperature scaling and reliability calculations
    training.py       Model training and comparison
    evaluation.py     Precision, recall, F1 and confusion matrix
  templates/
  static/
scripts/
  generate_dataset.py
  evaluate_vignettes.py
  build_docs.py
  load_test_api.py
data/
  symptom_data.csv
models/
  metrics.json
tests/
docs/
Dockerfile
Makefile
```

The dataset generator creates 3,000 synthetic records containing 50 symptoms across 15 conditions. The test suite includes unit, API, safety, accessibility, property-based and load tests. The documentation folder contains the datasheet, model card and demo script.

## Request flow and design

Both the web form and JSON API use the shared `service.run_check` workflow. It validates and normalises input, checks red flags and context rules, runs the model, creates explanations and follow-up questions, and produces referral guidance. Red-flag checks run independently before prediction, so an urgent warning is not dependent on the ML model. The optional language-model summary receives only the completed result and cannot modify the prediction.

The application is separated into layers: symptom parsing and safety logic do not depend on the ML package; the model does not depend on Flask; and both web and API requests use the same service. This keeps validation and safety behaviour consistent.

## Model training

### Dataset

`scripts/generate_dataset.py` defines symptom-probability profiles for 15 conditions and generates 200 synthetic examples for each using a fixed random seed. A small amount of unrelated symptom noise creates overlap between classes. Each record contains a binary vector for 50 symptoms and its condition label.

### Training and selection

The training process compares `MultinomialNB`, `BernoulliNB`, and `LogisticRegression` using an 80/20 stratified split. Each model is evaluated on:

- **Full reporting:** all generated symptoms are present.
- **Partial reporting:** 30% of present symptoms are randomly hidden to represent incomplete user input.

The model with the lowest log loss on partial reporting is selected and then fitted on the full dataset.

| Model | Scenario | Accuracy | Top-3 | Log loss |
|---|---|---:|---:|---:|
| MultinomialNB | Full | 0.930 | 0.990 | 0.225 |
| MultinomialNB | Partial | 0.805 | 0.938 | 0.587 |
| BernoulliNB | Full | 0.953 | 1.000 | 0.152 |
| BernoulliNB | Partial | 0.792 | 0.940 | 0.674 |
| LogisticRegression | Full | 0.923 | 0.997 | 0.217 |
| LogisticRegression | Partial | 0.770 | 0.932 | 0.683 |

**Selected model: MultinomialNB.** BernoulliNB performs better with complete input, but it treats unmentioned symptoms as absent. MultinomialNB uses only the symptoms the user actually enters, making it more suitable for partial reporting.

The selected model's per-condition precision, recall, F1 and confusion matrix are also calculated for both scenarios. Macro F1 is 0.93 for full reporting and 0.80 for partial reporting. These results are displayed on the `/model` page.

## Main design choices

- **Naive Bayes:** The dataset is small, synthetic and profile-based. Naive Bayes is quick, needs little tuning and is easy to explain. Its independence assumption is a limitation, and confidence scores indicate similarity to generated profiles—not the probability that someone has a condition.
- **Avoiding weak predictions:** Conditions below 5% are hidden. If the best score is below 20%, or no symptoms are recognised, the app explains why it cannot provide a useful ranking instead of guessing.
- **Model explanations:** The app uses the model's log probabilities to show which entered symptoms support each condition. This avoids adding a separate approximate explanation library.
- **Follow-up questions:** Questions are selected from symptoms that differ most across the top three conditions. Explicit “No” answers reduce a condition's score using the probability of that symptom being absent; symptoms not mentioned remain neutral.
- **Independent safety rules:** Red-flag combinations and context rules are maintained separately from the statistical model. They are auditable and tested against the symptom vocabulary, but are illustrative rather than clinically validated.
- **Referral guidance:** Specialist suggestions are lookup-based rather than generated by the model. Severity and safety rules determine urgency, and a GP remains the fallback.
- **Input interpretation:** Negations and typo suggestions require user confirmation. This prevents the parser from silently changing the meaning of an entry. The rules are English-only.
- **Calibration and unusual inputs:** Temperature scaling is retained only when it improves held-out log loss. An unusual-combination guard can abstain from ranking unfamiliar symptom sets, but it is a coarse safeguard rather than a dependable out-of-distribution detector.
- **Age and optional details:** Duration, onset, severity score and age can increase caution. They do not reweight model predictions. Age-based plausibility filtering only removes selected unlikely conditions and does not change remaining scores.
- **Privacy:** Saved results are associated with a random anonymous session ID, scoped to that session and removed after the configured retention period. There are no user accounts.
- **Exports:** CSV output is protected against spreadsheet formula injection. FHIR-style output is illustrative and is not a validated FHIR profile.
- **API protection:** The JSON API accepts JSON content and uses per-IP rate limiting. It does not use session authentication; authentication is outside this demo's scope.
- **Optional AI summary:** The language model only rewrites an already-generated result. It is off unless configured and requested by the user. Errors or unsuitable responses are discarded, and the summary is labelled as AI-generated.
- **Testing and observability:** Vignettes focus on under-triage, since missing an emergency is more serious than recommending extra care. Structured logs use an allowlist and exclude user-entered text. Model versions are recorded and exposed through `/healthz`.

## Dependencies

| Package | Role |
|---|---|
| Flask | Web framework |
| scikit-learn, numpy, pandas, joblib | Model training, inference, data handling and persistence |
| pytest | Automated tests |
| gunicorn | WSGI server used by Docker |
| anthropic | Optional AI summary integration |
| hypothesis | Development-only property-based testing |

## Security

- Symptom input is restricted to allowed characters and limited to 500 characters and 15 symptoms. Request bodies are capped at 16 KB.
- SQL statements are parameterised, and templates automatically escape displayed content.
- Form POST requests use CSRF protection. The JSON API requires `application/json` and is rate-limited.
- Security headers include Content Security Policy, `X-Content-Type-Options` and `Referrer-Policy`.
- Follow-up answers and hidden symptom fields are checked against the recognised vocabulary.
- CSV exports neutralise formula-like values.
- Secrets are provided through environment variables and are not stored in the repository or Docker image.
- The container runs as an unprivileged user.
- Saved results are isolated by anonymous session and expire after 30 days by default.
- Authentication and deployment are outside the project's stated scope; access to saved results depends on the browser's session cookie.

## Safety and limitations

HealthTrack AI is a **demo based on synthetic data**, not a medical device. It does not provide diagnosis, treatment, medication or dosage advice.

- Safety rules operate independently of the model and can raise—but not lower—the care level. Self-care wording is only shown when the user explicitly selects mild and no rule raises the level.
- Safety thresholds and symptom combinations are examples for this project, not clinically validated guidance.
- Confidence values are calibrated against the synthetic data generator and do not represent real-world illness probabilities.
- The system covers 50 symptoms and 15 conditions. Unknown symptoms are reported and excluded from prediction.
- Negation and typo interpretation is rule-based and English-only; corrections are never applied without confirmation.
- The FHIR-style export has no validated clinical codes and has not been checked against an external FHIR validator.
- Diary dates use UTC, and saved entries expire according to the retention setting.
- Accessibility tests check rendered HTML structure and colour tokens, but do not replace a full screen-reader or browser accessibility audit.
- Logs intentionally omit symptom text, which limits some debugging detail.
- The written vignette cases are regression checks, not independent clinical validation. A passing test suite does not establish real-world safety.
- The unusual-combination guard is limited and may not identify every unfamiliar input.
- The UI was checked in Chrome at desktop and 578px widths. The exact 390px phone layout and other browsers were not fully tested.
- Docker, a live GitHub Actions run, Python 3.10 execution on the development machine, and the optional summary with a valid API key were not fully verified in the original development environment.

## Testing

Run all tests using:

```bash
python -m pytest
```

The suite covers symptom parsing, model behaviour, follow-up questions, referrals, safety rules, vignette evaluation, context validation, typo and negation handling, diary entries, accessibility, property-based checks, event logging, API contracts, load behaviour, FHIR-shaped exports, calibration, saved-result storage, rate limiting, AI summaries, and application routes.

Install `requirements-dev.txt` to run the optional Hypothesis tests.

## AI assistance and verification

The original project documentation records the use of Claude (Anthropic) as a coding assistant, including help with the initial project structure, synthetic dataset generator, model training and evaluation, Flask application, templates, styles, tests and README.

A later Claude Code session in VS Code contributed features in separate, reviewed increments. These included the interface updates, model explanations, follow-up logic, referral and safety rules, model insights, saved-result exports, JSON API, rate limiter, Docker setup, CI workflow, optional AI summary, vignette evaluation, privacy and retention, context rules, calibration, input interpretation, age handling, symptom diary, FHIR-shaped export, accessibility checks, property-based tests, structured logging, model versioning, generated documentation and API contract tests.

The project notes report that tests were run during development, features were exercised in Chrome, API responses and exports were checked with curl, and several issues were corrected. These included the follow-up “No” answer not changing scores, under-triage cases, test assertions, and inaccurate wording about model calibration.

**Before submitting:** revise this section so it accurately reflects the AI tools you used, the code you personally reviewed or changed, and the tests you actually ran. Do not claim verification you did not perform.
