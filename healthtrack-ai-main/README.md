# HealthTrack AI - Patient Symptom Checker

A small web app where a patient types their symptoms and gets a ranked list of
possible conditions with confidence scores, the reasons behind each one, follow-up
questions that narrow the result down, and an urgent-care warning when a dangerous
combination is entered. Results can be saved, exported and queried through a JSON API.
It is a **fictional demo** trained on **synthetic data**: it is not medical advice.

- **Stack:** Python 3.10+, Flask, scikit-learn, SQLite, pytest
- **No external services or API keys needed.** Everything runs locally. An optional
  AI-generated summary is switched on only if you set `ANTHROPIC_API_KEY`.

## Quick start

```bash
git clone https://github.com/MADDALAGAYATHRI/healthtrack-ai.git && cd healthtrack-ai
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt          # add requirements-dev.txt for the property-based tests

python -m healthtrack.app                              # http://127.0.0.1:5000
```

On macOS, port 5000 is often taken by AirPlay Receiver. Use another port:

```bash
flask --app "healthtrack.app:create_app" run --port 5050   # http://127.0.0.1:5050
```

The model trains automatically on first launch if `models/symptom_model.joblib`
is missing (takes about a second). To train it explicitly and see the evaluation:

```bash
python -m healthtrack.ml.training
```

Run the tests:

```bash
python -m pytest
```

### Make shortcuts (macOS/Linux)

| Command | Does |
|---|---|
| `make install` | Create `.venv` and install requirements |
| `make data` | Regenerate `data/symptom_data.csv` (seeded, so the file is identical) |
| `make train` | Train, compare models, write `models/metrics.json` |
| `make run` | Dev server on port 5050 (`make run PORT=8000` to change) |
| `make test` | Run the test suite |
| `make install-dev` | Also install the dev-only test tool (hypothesis) |
| `make load` | Short load test of `POST /api/predict` against a running server |
| `python scripts/evaluate_vignettes.py` | Triage evaluation on the 55 hand-written vignettes (`--details` lists each) |
| `make docker-build` / `make docker-run` | Build and run the container on port 8080 |

### Docker

```bash
docker build -t healthtrack-ai .
docker run --rm -p 8080:8080 -e SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')" healthtrack-ai
```

The image runs as an unprivileged user, trains the model at build time and contains no
secrets: `SECRET_KEY` (and optionally `ANTHROPIC_API_KEY`) are passed at run time.

### Continuous integration

`.github/workflows/tests.yml` installs the requirements and runs `pytest` on Python 3.10 and
3.12 for every push and pull request.

### Configuration

All optional, read from the environment:

| Variable | Purpose |
|---|---|
| `SECRET_KEY` | Signs the session (CSRF token). A random key is generated per process if unset. |
| `DB_PATH`, `MODEL_PATH`, `METRICS_PATH` | Where saved results, the model and the training report live |
| `RETENTION_DAYS` | How long saved results are kept (default 30; whole days, at least 1) |
| `ANTHROPIC_API_KEY` | Turns on the optional AI-generated summary |
| `EVENT_LOG=0` | Turn off the structured event log lines on stderr (on by default) |
| `FLASK_DEBUG=1` | Flask debug mode (development only) |

## How to use the app

1. Open the home page and type symptoms separated by commas (for example
   `fever, chills, body aches`), or pick them from the symptom list. Everyday phrases
   such as "tummy ache" or "throwing up" are mapped to the model's terms.
   You can filter the symptom list, or start from one of the examples in the sidebar.
   Write it the way you would say it: "no fever but chills" or "without cough" are understood, and a
   typo such as "hedache" is offered a correction. Anything negated or corrected is shown on an
   **Is this what you meant?** page first, and nothing is checked until you confirm or edit it.
2. Choose **Check symptoms** to see ranked conditions with confidence bars. Each condition
   says which of your symptoms drove it ("Mostly because of: chills, body aches").
3. If the top matches are close, **Help narrow it down** asks up to three yes/no questions and
   says why each is asked. *Yes* adds the symptom; *No* records that you don't have it. Both
   re-check the result and the page says what changed. Try `fever, cough` (Influenza 48% vs
   COVID-19 45%): *Yes* to chills gives Influenza 97%; *No* to chills makes COVID-19 the top match (71%).
4. Say **how bad it feels** (mild, moderate, severe, or not sure). The **Who to see** card names
   the kind of doctor for the top condition and how soon (for example a throat infection points to
   an ENT specialist, a migraine to a neurologist), and mentions other specialists for organ-specific
   symptoms such as blurred vision. A severe symptom such as high fever or chest pain makes the
   case severe whatever you selected. If you leave severity as "Not sure" the advice is "see a doctor",
   never self-care: only an explicit "Mild" earns self-care wording.
   The optional **More details** (how long, how it started, severity 1-10, age group) can only raise
   the care level (a baby under 1 or an adult 65+ is never advised self-care), and the page lists what raised it ("Raised because: fever for 4 days"). Try `fever, cough,
   body aches` + Mild + 4 days, or `severe headache` + Sudden.
5. If you enter an urgent combination (for example `chest pain, shortness of breath`), a red
   **Get urgent medical help** banner appears above the results, whatever the model predicts.
6. If the symptoms together fit no known condition (for example `nosebleed, itching, loss of
   smell`) the page says the combination is unusual and ranks nothing, rather than guessing.
7. Choose **Save result** to keep a copy, or **Print or save as PDF**. **Saved results** lists
   them, filters them by symptom or condition (works with or without JavaScript), opens a
   detail page with the full ranking, deletes them, and exports everything as **CSV** or **JSON**.
   Add a result to a named **diary episode** when you save it: **Diary** shows a day-by-day timeline
   of how your symptoms changed. A saved result can also be downloaded as **FHIR-style JSON**
   (illustrative, not a validated FHIR profile).
   Saved results are private to your browser and expire after 30 days; **Privacy and your data**
   (footer, `/privacy`) says exactly what is stored and has a confirmed **Delete all my data** button.
8. **How the model works** (`/model`) shows the model comparison, per-condition precision,
   recall and F1, a colour-coded confusion matrix, a reliability table showing whether "70% confident"
   is right about 70% of the time, and the model's intended use and limitations.
9. With `ANTHROPIC_API_KEY` set, the results page offers **Get an AI-generated summary**: a
   2-3 sentence plain-language explanation of the result, clearly labelled as AI-generated.

### JSON API

The full description is an OpenAPI 3 document: `healthtrack/openapi.json`, also served at `/api/openapi.json`.
`GET /healthz` reports the model version and uptime.

`POST /api/predict` takes a list or a comma-separated string, plus optional `"severity"`
(`mild`, `moderate`, `severe`), `"duration_value"` with `"duration_unit"` (`hours` or `days`),
`"onset"` (`sudden`, `gradual`) and `"severity_score"` (1-10), and returns the same analysis as the web page:

```bash
curl -s -H 'Content-Type: application/json' \
     -d '{"symptoms": ["fever", "cough"]}' http://127.0.0.1:5050/api/predict
```

```json
{
  "symptoms": {"recognised": ["fever", "cough"], "unrecognised": []},
  "predictions": [
    {"condition": "Influenza", "confidence": 0.4754, "reasons": ["fever", "cough"]},
    {"condition": "COVID-19", "confidence": 0.4475, "reasons": ["fever", "cough"]}
  ],
  "follow_up_questions": ["chills", "loss of smell", "loss of taste"],
  "referral": {"condition": "Influenza", "specialist": "General practitioner (GP)", "urgency": "routine",
               "severity": null, "advice": "Book a GP appointment in the next few days."},
  "care_level": "routine",
  "alerts": [],
  "disclaimer": "Demo trained on synthetic data. Not medical advice or a diagnosis."
}
```

| Status | When |
|---|---|
| 200 | Prediction made (red-flag `alerts` and `urgent_advice` included when triggered) |
| 400 | Invalid JSON, missing or wrongly typed `symptoms`, an invalid `severity`, duration, onset or score, or symptoms that fail validation |
| 413 | Body over 16 KB |
| 415 | Body is not `application/json` |
| 422 | Valid input but no prediction (nothing recognised, too uncertain, or an unusual combination); body still carries `symptoms` and `alerts` |
| 429 | More than 30 requests per minute from one IP; see the `Retry-After` header |

## Requirements coverage

| Requirement | Priority | Where |
|---|---|---|
| Symptom form, at least one symptom required | Must | `healthtrack/symptoms.py`, `templates/index.html` |
| ML model on a mock symptom/condition dataset | Must | `scripts/generate_dataset.py`, `healthtrack/ml/` |
| Results page with confidence scores and save option | Should | `templates/results.html`, `healthtrack/storage.py` |
| Graceful handling when no prediction can be made | Should | `healthtrack/ml/model.py` (`PredictionError`), `service.py` |
| README and documented training process | Could | this file, `models/metrics.json`, `/model` page |
| Extra: why each condition was suggested | - | `SymptomModel.explain` in `ml/model.py` |
| Extra: adaptive follow-up questions | - | `healthtrack/followup.py` |
| Extra: red-flag urgent-care rules beside the model | - | `healthtrack/safety.py` |
| Extra: severity, duration, onset and "which doctor to see" | - | `referrals.py`, `context.py`, `safety.py` (`ContextRule`) |
| Extra: vignette safety evaluation (under-triage metric) | - | `vignettes.py`, `scripts/evaluate_vignettes.py`, `tests/vignettes.json` |
| Extra: per-session ownership, expiry, privacy page | - | `storage.py`, `privacy.py`, `templates/privacy.html` |
| Extra: calibration, unusual-combination guard, reliability chart | - | `ml/calibration.py`, `templates/model.html` |
| Extra: negation and typo handling with a confirm step | - | `interpret.py`, `templates/confirm.html` |
| Extra: age group as a safety escalator and plausibility filter | - | `context.py`, `safety.py` |
| Extra: symptom diary (named episodes, day-by-day timeline) | - | `diary.py`, `templates/timeline.html` |
| Extra: illustrative FHIR R4-shaped export | - | `fhir.py` |
| Extra: accessibility audit tests | - | `tests/a11y.py`, `tests/test_accessibility.py` |
| Extra: property-based tests, load test | - | `tests/test_properties.py`, `scripts/load_test_api.py` |
| Extra: structured logs without symptom text, model version | - | `events.py`, `ml/training.py` |
| Extra: datasheet, model card, OpenAPI description | - | `docs/DATASHEET.md`, `docs/MODEL_CARD.md`, `healthtrack/openapi.json` |
| Extra: cross-check of profiles against DDXPlus | - | `scripts/crosscheck_ddxplus.py`, `docs/CROSSCHECK_DDXPLUS.md` |
| Extra: model insights page and model card | - | `ml/evaluation.py`, `insights.py`, `templates/model.html` |
| Extra: saved-result detail, filter, CSV/JSON export | - | `saved_results.py`, `templates/saved_detail.html` |
| Extra: JSON API with per-IP rate limiting | - | `api.py`, `ratelimit.py` |
| Extra: optional AI-generated summary (GenAI) | - | `llm_explainer.py` |
| Extra: Docker, CI, Makefile | - | `Dockerfile`, `.github/workflows/tests.yml`, `Makefile` |

## Project layout

```
healthtrack/
  app.py            Flask factory, thin routes, CSRF, security headers
  service.py        Glue: parse -> red flags -> predict -> explain -> follow-ups
  symptoms.py       Parsing, normalisation, synonyms, validation (no ML imports)
  safety.py         Red-flag rules and duration/onset/score rules, as data, independent of the model
  context.py        Validated optional duration, onset, 1-10 severity score and age group
  interpret.py      Negation and typo reading with explicit confirmation (no ML imports)
  diary.py          Episode names and the day-by-day timeline
  fhir.py           Illustrative FHIR R4-shaped export and a structure check
  events.py         Structured JSON log events that cannot contain user text
  openapi.json      OpenAPI description of the JSON API (served at /api/openapi.json)
  referrals.py      Severity, which specialist to see and how soon (data tables + one function)
  followup.py       Picks distinguishing yes/no questions; folds answers into the form
  insights.py       Shapes models/metrics.json for the /model page (colour levels, sorting)
  saved_results.py  Filter saved results; JSON/CSV export with formula-injection guard
  api.py            Blueprint for POST /api/predict (reuses service.run_check)
  ratelimit.py      In-memory sliding-window rate limiter, per client IP
  llm_explainer.py  Optional AI summary (Anthropic), off unless ANTHROPIC_API_KEY is set
  storage.py        SQLite store for saved results: per-owner, expiry, migration (parameterised)
  privacy.py        Anonymous session id and retention setting
  vignettes.py      Runs hand-written cases through the service; accuracy, under-/over-triage
  ml/model.py       SymptomModel: vectorise, predict, explain, calibration, unusual guard, save/load
  ml/calibration.py Temperature scaling, ECE, reliability table, unusual-combination score
  ml/training.py    Train, compare candidates, evaluate, write metrics report
  ml/evaluation.py  Per-condition precision/recall/F1 and confusion matrix
  templates/, static/
scripts/generate_dataset.py   Seeded synthetic dataset generator
scripts/evaluate_vignettes.py Triage evaluation report (exit code 1 on any under-triage)
data/symptom_data.csv         Generated dataset (3,000 rows, 50 symptoms, 15 conditions)
models/metrics.json           Evaluation report from the last training run
tests/                        646 tests (+ vignettes.json)
scripts/build_docs.py         Generates docs/DATASHEET.md and docs/MODEL_CARD.md (a test fails if they drift)
scripts/load_test_api.py      Short stdlib load test for the API
docs/                         DATASHEET.md, MODEL_CARD.md, DEMO_SCRIPT.md (talk track for the demo video)
requirements-dev.txt          Development-only extras (hypothesis)
Dockerfile, Makefile, .github/workflows/tests.yml
```

### How a request flows

```
POST /check  (app.py: CSRF, thin route)        POST /api/predict  (api.py: rate limit, JSON only)
   |                                               |
   v                                               |
interpret.interpret     negation / typos -> confirm page first |
followup.apply_answer   fold a Yes/No answer       |
   |                                               |
   v                                               v
service.run_check  <-------------------------------'
   |-- symptoms.parse_symptoms     validate, normalise, split known / unknown
   |-- safety.check_red_flags      urgent rules (runs first, never depends on the model)
   |-- safety.check_context_rules  duration / onset / score rules (can only raise the level)
   |-- SymptomModel.predict        calibrated ranking, or "no prediction" / "unusual combination"
   |-- SymptomModel.explain        top supporting symptoms per condition
   |-- followup.suggest_followups  questions that separate the top 3
   '-- referrals.recommend         which specialist, how soon; raised by the context rules (max, never lower)
   |
   v
results.html  or  JSON
   |
   '-- POST /summary (on demand) -> llm_explainer.summarize(result)  -> labelled AI summary, or nothing
```

Dependencies only point downwards: `symptoms.py` and `safety.py` import nothing from the
ML layer, `ml/` knows nothing about Flask, and the web routes and the API both go through
`service.run_check`, so validation, safety rules and predictions cannot drift apart. The LLM
only ever sees the finished `CheckResult`; it cannot change the prediction.

## Model training process

**Data.** `scripts/generate_dataset.py` defines a symptom probability profile for
each of 15 conditions (for example, Influenza: fever 0.9, body aches 0.85, ...)
and samples 200 synthetic patients per condition with a fixed seed. A small amount
of noise (3% chance of an unrelated symptom) makes classes overlap as real cases do.
Each row is a binary vector over 50 symptoms plus the condition label.

**Candidates.** `MultinomialNB`, `BernoulliNB` and `LogisticRegression` are trained on an
80/20 stratified split and evaluated in two scenarios:

- **Full reporting:** the test rows exactly as generated.
- **Partial reporting:** each present symptom is hidden with probability 0.3, because real
  users list only some of their symptoms.

**Selection.** The model with the lowest log loss under partial reporting is chosen
(best-calibrated probabilities in realistic use), then refit on all data.
Latest run (`models/metrics.json`):

| Model | Scenario | Accuracy | Top-3 | Log loss |
|---|---|---|---|---|
| MultinomialNB | full | 0.930 | 0.990 | 0.225 |
| MultinomialNB | partial | 0.805 | 0.938 | 0.587 |
| BernoulliNB | full | 0.953 | 1.000 | 0.152 |
| BernoulliNB | partial | 0.792 | 0.940 | 0.674 |
| LogisticRegression | full | 0.923 | 0.997 | 0.217 |
| LogisticRegression | partial | 0.770 | 0.932 | 0.683 |

**Selected: MultinomialNB.** BernoulliNB wins on complete data, but it treats a symptom you
did not mention as evidence the symptom is absent. That is wrong for this app, and it
loses under partial reporting. MultinomialNB only uses the symptoms that were entered.

**Per-condition evaluation.** For the selected model, training also records precision,
recall, F1 and a confusion matrix on the held-out split in both scenarios (macro F1 0.93 full,
0.80 partial). They are shown on the `/model` page.

## Key decisions and trade-offs

- **Naive Bayes over something heavier.** The data is small, binary and synthetic. NB is fast,
  needs no tuning and is easy to explain. The trade-off is that it assumes symptoms are
  independent, which on real data can make it **overconfident** when several symptoms fit one
  profile. On this synthetic data the independence assumption holds by construction, so the
  calibration step below actually finds it slightly *under*-confident. Either way a score means
  "matches this profile closely", not "this is the chance you are ill". The results page says so.
- **Thresholds, not guesses.** Conditions under 5% are hidden. If the best candidate is under
  20%, or none of the symptoms are recognised, the user sees an explanation instead of a
  misleading ranking (`NoPredictionError`, `UnrecognisedSymptomsError`).
- **Separation of concerns.** Input parsing has no ML dependency, the model wrapper knows nothing
  about Flask, and the routes are thin. Each layer is tested on its own.
- **Server-side recompute on save (and on summary).** These endpoints re-validate and re-predict
  from the symptom text. Scores sent by the browser are never trusted or stored.
- **Works without JavaScript.** The symptom picker, filters, examples and print button are
  progressive enhancements over plain forms.
- **Explanations from the model itself, not a separate explainer.** Naive Bayes scores a
  condition by adding log P(symptom | condition) for every entered symptom. For each entered
  symptom we show that term minus log of the *average* P(symptom | other conditions): a
  log-likelihood ratio. Positive means "this symptom points to this condition more than to a
  typical alternative". It is exact for this model, costs one numpy operation and needs no
  extra library (SHAP/LIME would be heavier and approximate). It only works for estimators
  with per-feature log probabilities; for others `explain` returns nothing and the line is hidden.
- **Follow-up questions by likelihood spread.** For the top 3 conditions we ask about the
  unentered symptoms whose P(symptom | condition) differs most between them. Expected
  information gain is the more principled choice, but it needs the posterior for both answers
  of every candidate; the spread is one line, easy to verify, and with Naive Bayes picks the same
  kind of symptom (strongly tied to some leaders, not others). With one candidate left, no
  questions are asked. The ruled-out list lives in a hidden form field (validated against the
  vocabulary), so the server stays stateless. **A "No" is evidence, an unmentioned symptom is not.**
  MultinomialNB ignores symptoms you did not mention, so on its own a "No" would change nothing
  (that was a bug: the buttons looked broken). An explicit "No" now multiplies each condition by
  1 - P(symptom present | condition), using the fitted training counts with add-one smoothing,
  then renormalises: a Bayes update, like adding the symptom but in the other direction. Unmentioned
  symptoms stay neutral. Example: *No* to chills drops Influenza from 48% to 16% because 73% of its
  patients have chills. Trade-off: the update assumes the user's "No" is reliable, and a
  wrongly denied symptom can sink the right condition.
- **A rule layer beside the model, not inside it.** The model only measures similarity to demo
  profiles: it has no idea of urgency, it can be confidently wrong, and it has no class for
  emergencies such as a heart attack (`chest pain, shortness of breath` ranks Hypertension
  first). Safety should never depend on one statistical component, so a small, auditable list of
  red-flag combinations in `safety.py` runs *before* the model and its banner shows even if
  prediction fails. Rules are plain data, a test checks every rule symptom exists in the model
  vocabulary (so a typo cannot silently disable a rule), and the rules are illustrative, not a
  validated triage protocol.
- **Specialist recommendations as data, not model output.** Which doctor to see is a lookup from
  the top condition (plus organ-specific symptoms such as blurred vision), and how soon depends on
  severity: red-flag alert means urgent care first, severe means soon, moderate means a GP visit in
  a few days, mild or unknown means watch and wait. Like the safety rules it is auditable, tested
  against the model's vocabulary (a test fails if a condition has no specialist) and does not depend
  on the ML model's confidence. A few symptoms (high fever, chest pain, shortness of breath, severe
  headache) force "severe" whatever the user selected, because people under-report. The mapping and
  wording are illustrative, not a clinical referral pathway; the top condition may be wrong, which
  is why the GP is always the fallback in the advice.
- **Per-condition metrics and a model card.** Overall accuracy hides which conditions fail.
  The detailed metrics use the model fitted on the training split only (the final refit on all
  data has seen the test rows). The weakest condition is Hypertension (F1 0.48 with partial
  reporting): only 16 of 40 test cases are found, and the most common misses go to Anemia and
  Migraine (5 each). In the generator Hypertension has no strong signature symptom (none above
  0.5), and its headache, dizziness, fatigue and blurred vision also appear in the Anemia and
  Migraine profiles. The confusion matrix is an HTML table whose colour comes from CSS classes
  (`cm-0`..`cm-5`), because the CSP forbids inline styles.
- **CSV export guarded against formula injection.** A cell starting with `=`, `+`, `-`, `@`, tab or
  carriage return is prefixed with `'` so Excel/Sheets show it as text. Symptom input is already
  whitelisted, but the guard sits at the output boundary so it also covers condition names and any
  future field. The filter runs in Python over the list (fine at demo scale; a large store would
  use a parameterised SQL query).
- **API without the form CSRF token, with a different defence.** CSRF abuses a victim's cookies.
  The API reads no session or cookie and changes no data, and it accepts only
  `Content-Type: application/json`. A cross-site page cannot send that without a CORS preflight,
  which fails because the app sends no CORS headers. Trade-off: the endpoint is public and
  unauthenticated (authentication is out of scope), so it is rate-limited instead.
- **A small rate limiter instead of a dependency.** `RateLimiter` keeps a deque of timestamps per
  IP (sliding window, thread lock, injectable clock for tests) and drops expired keys so memory
  stays bounded. Trade-offs: counters live in one process (reset on restart, not shared between
  workers; production would use Redis or similar), and behind a reverse proxy every client shares
  the proxy's IP unless `ProxyFix` is configured.
- **Optional GenAI summary, kept outside the decision path.** The ML model and the rules make
  every decision; the LLM only rewords the finished result for a patient.
  - *Privacy:* it is off without `ANTHROPIC_API_KEY`, and even then a call happens only when the
    user clicks the button, which says what will be sent. The prompt contains only recognised
    symptom names and our model's output; unrecognised free text is never sent, and the app has
    no personal data to send.
  - *Hallucination:* the system prompt forbids new diagnoses and treatment advice; a summary that
    names any of our conditions outside the result is discarded; refused or truncated answers are
    dropped; the text is labelled "AI-generated summary", auto-escaped, and shown below the real
    results, never instead of them. The guard cannot catch a condition outside our 15 names, which
    is why the label and the disclaimer stay.
  - *Reliability:* 20-second timeout, no retries, and any error returns nothing, so the page works
    exactly as without a key. Model `claude-opus-5-5` at low effort (the output is three
    sentences), with the API's server-side fallback in case the request is declined.
  - *On demand, not on every check:* it would otherwise add latency and cost to every request and
    send data the user did not ask to share.
- **One gunicorn worker in Docker.** The rate limiter, and the session key if `SECRET_KEY` is not
  set, live in process memory, so several workers would not share them; threads handle
  concurrency instead.
- **Vignette evaluation and why under-triage is the safety metric.** `tests/vignettes.json` holds 55
  hand-written cases (16 emergency, 11 urgent, 15 see-a-doctor, 13 self-care; 15 of them use duration,
  onset, score or age) that go through `service.run_check`, exactly as the app does. Accuracy treats a
  too-cautious answer and a too-relaxed one as equally wrong, which hides the difference that matters:
  telling someone with an emergency to rest at home can hurt them, while telling someone with a
  cold to see a doctor only costs time. So `scripts/evaluate_vignettes.py` reports **under-triage**
  (advice less urgent than the case needs) separately from over-triage, and a test fails if any
  emergency case is not triaged as an emergency. The first run found five real under-triaged cases
  (no rule for fever with a severe headache and light sensitivity, none for swelling with wheezing,
  and an unset severity was read as "mild" = self-care). I fixed the rules, not the vignettes: two
  new red-flag rules, and an unset severity now means "see a doctor". **Limits:** I wrote the
  vignettes while knowing the rules, so a 100% pass is a regression guard, not independent
  validation, and none of this is clinically validated.
- **Details can only raise the care level.** Duration, onset and a 1-10 score are optional
  (`context.py` validates them). `ContextRule`s in `safety.py` are plain data, and a rule must have an
  onset, duration or score condition (otherwise it belongs in the red-flag list; the constructor
  refuses it). The care level is the maximum of the base level and every rule that fires, so leaving
  a field blank or entering a low value cannot lower it; a test checks this for every vignette across
  a grid of details and for each field filled in on top of others. Only rules that actually lifted the
  level are listed ("Raised because: fever for 4 days"). All thresholds (fever 3 days, score 7 and 9,
  vomiting 2 days, a week of any symptom) are **illustrative, not clinical**.
- **Private by default, expiring by default.** Saved results used to be shared by everyone using the
  database. Each browser now gets a random server-generated id inside the signed session cookie
  (`privacy.py`; never derived from input), and every query filters on it, so another session gets a
  404 even when guessing ids. Rows are purged after `RETENTION_DAYS` (30) whenever saved data is
  touched, and **Delete all my data** (CSRF-protected, needs a ticked box so it works without
  JavaScript) removes only the caller's rows. A migration adds the owner column to existing
  databases without deleting rows: old ownerless rows are unreachable and expire with the rest.
  Trade-offs: if `SECRET_KEY` is unset it is random per process, so a restart orphans everyone's
  rows until they expire; clearing cookies loses access to your own saved results (that is the
  price of having no accounts); the id is signed, not encrypted, so a user can read their own.
- **Calibration by temperature scaling, with an honest verdict.** Predictions are rescaled by one
  number T (probabilities to the power 1/T, renormalised), fitted on out-of-fold predictions on the
  training split with symptoms randomly hidden, and compared with the uncalibrated model on the
  held-out partial-reporting split; it is kept only if log loss improves. Result: log loss 0.587 to
  0.576, expected calibration error 0.047 to 0.023, T = 0.83. T keeps the ranking, so explanations,
  follow-up questions and the "No" update are unaffected; sklearn's `CalibratedClassifierCV` was
  considered but wraps the model and would hide the Naive Bayes counts those features use. **This
  only calibrates the model to my data generator, not to reality**; the `/model` page says so next to
  the reliability table, which is itself not perfect (the 80-90% bin is right 76% of the time).
- **Abstain on unusual combinations, and be honest about how weak the guard is.** With two or more
  symptoms, the best-fitting condition's mean log P(symptom present | condition) is compared with a
  threshold set at the 1% quantile of realistic (partially reported) training inputs. Below it the
  app ranks nothing and says the combination is unusual; red flags and the care level still apply, and
  it never reads as self-care. Measured: it flags about 2% of realistic held-out inputs but only about
  23% of 2,000 random symptom sets, so it is a coarse guard, not a reliable out-of-distribution
  detector. A single symptom is never "a combination". A model file saved before calibration is
  retrained instead of used silently.
- **Interpreting free text, and why a confirm step.** People write "no fever but chills" and
  "hedache". `interpret.py` splits on commas and "but", reads a leading negation word (no, not,
  without, never had, don't have...), splits a negated list ("no fever or cough") and keeps symptom
  names that contain "and" whole ("cold hands and feet"). Typos get up to three `difflib` suggestions
  (similarity 0.75, words of 4+ letters). The risk with any such parser is a silent wrong guess, so
  nothing is applied silently: negations and corrections appear on a confirm page, the user must pick
  each correction (radio buttons with no default, `required`), and the server re-derives the
  offered (typo, choice) pairs itself, so a forged correction is ignored and an unconfirmed typo is left
  out. A symptom entered both as present and absent counts as present, so negation can never hide a red
  flag. **Trade-off:** clean input with nothing to interpret goes straight to results (its "Based on"
  line already shows how it was read), so the confirm step is "whenever the reading differs from the
  words", not on every check, to avoid a pointless extra click. Unrecognised words with no suggestion
  are reported on the results page as before. English only, and "no" negation is a fixed list of
  phrases, not language understanding.
- **Age can only raise caution, and never reweights the model.** The age group joins the same
  `ContextRule`s as duration and score (a rule may now be conditioned on an age band), so the care
  level is still a maximum. A small table hides conditions that are very unlikely for an age group
  (Type 2 Diabetes and Hypertension under 1: **illustrative, not clinical**). It only *removes* entries,
  never recomputes or renormalises the rest (a test checks the remaining scores are identical), and the
  page lists what was hidden. There is no real data to justify reweighting. The age group is used for
  the check and not stored with saved results. **Sex is deliberately not collected:** none of the 15
  conditions is sex-specific, so it would change nothing, and pregnancy advice is something the project
  must not give.
- **Diary = a name on saved rows.** An episode is an optional, validated name (letters, digits,
  spaces, hyphen, apostrophe, full stop; 40 characters; compared case-insensitively) stored on the
  existing saved-result row, so session ownership, 30-day expiry and delete-all work with no new
  code, and a migration adds the column to existing databases. The timeline groups entries by UTC day,
  shows an accessible symptom-by-day matrix and what was new or no longer reported, and uses the
  spelling first used. Trade-off: because entries expire after 30 days, a long episode loses its
  oldest days, and days are UTC, not local.
- **FHIR export: shaped like FHIR, honest about not being validated.** One `Observation` per symptom
  (preliminary, survey, `valueBoolean`) and one `Condition` per suggestion with
  `verificationStatus` **unconfirmed** and a note that the score is not a probability of illness, in a
  collection `Bundle` with deterministic ids. No SNOMED/ICD/LOINC codes are invented (the symptom names
  have no validated mapping, so everything is plain `text`), there is no `Patient` (no identity is
  stored), and the bundle and each resource are tagged "illustrative, not a validated FHIR profile".
  `validate_bundle` checks the structure documented in `fhir.py` and nothing more: it is not a FHIR
  validator. Values are JSON-encoded, so hostile text stays data.
- **Accessibility checks, and what they are not.** `tests/a11y.py` is a small standard-library HTML
  auditor run over 15 rendered page states (including the urgent banner, confirm step and error pages):
  language, title, one `h1`, heading order, landmarks, a working skip link, an accessible name for every
  control, label and `aria-describedby` targets, duplicate ids, table headers, radio groups in a
  fieldset, no positive `tabindex`, no inline script or style. The real colour tokens in `style.css` are
  checked against WCAG AA (4.5:1). A test feeds it 17 deliberate defects to prove it finds them. I did
  not use Playwright with axe-core: it needs a browser download and an npm package, and a dependency-free
  check is runnable by anyone. **It is not axe**: it cannot judge focus order, rendered contrast or
  screen-reader behaviour, so keyboard tab order was also checked by hand in Chrome.
- **Property-based tests found a real bug, and one honest exception.** With `hypothesis` (dev-only,
  `requirements-dev.txt`; the tests skip if it is missing) the parsers and validators are checked to
  raise only `SymptomInputError` for any text, `csv_safe` output never starts with a formula
  character, calibration keeps the ranking, and the **rule-based care level never decreases as symptoms
  or details are added**. It immediately found an under-triage: when extra symptoms made a case an
  "unusual combination", the no-prediction path ignored severity and dropped an "urgent" case to "see
  a doctor". The level for an unassessed case is now never below what severity and red flags imply
  (`referrals.base_urgency`, `service.rule_level`). It also showed the *statistical* unusual-combination
  guard is not monotonic: adding a symptom can make a case assessable again, and for a user who chose
  Mild that means self-care instead of the "could not assess" floor of "see a doctor". The rule level
  itself did not fall. I documented that exception and test it rather than weaken the property, and a
  mutation check confirmed the property tests fail when the rules are deliberately made non-monotonic.
  The load test (`scripts/load_test_api.py`) runs against a real in-process server and shows the rate
  limiter allows exactly its quota under concurrency.
- **Logs that cannot hold what a user typed.** `events.py` writes one JSON line per event from a fixed
  allowlist (check completed, red flag fired, no prediction and why, confirm shown, saved, data
  deleted, API status, model loaded). A field value may only be a number, a boolean or a short
  identifier-like token (a rule id, a care level); anything else, including any free text, is replaced
  with `<redacted>` and the field is named, so user text cannot reach the logs even by mistake, and
  logging never raises. A test pushes a distinctive word through the web routes and the API and checks
  it appears in no log record. Each trained model gets a stable version (a hash of the dataset, settings
  and scikit-learn version); `/healthz` reports it with uptime and every saved result is stamped with it.
  Trade-off: counts and codes are less useful for debugging than the actual input, on purpose.
- **Generated docs that cannot drift, and an API contract test.** `scripts/build_docs.py` writes the
  datasheet and model card from the real dataset, generator profiles and `metrics.json`, and a test fails
  if the committed files differ from what it would write. The OpenAPI description is JSON (PyYAML is not
  a dependency) and a contract test checks that every documented status is actually returned with a body
  that validates against its schema, every documented request field is accepted, and no response has an
  undocumented field.
- **Model file not committed.** `*.joblib` is git-ignored and rebuilt on demand (at build time in
  Docker), so a pickle built with one scikit-learn version is never loaded by another.
  `metrics.json` is committed.

## Dependencies

| Package | Why |
|---|---|
| Flask | Web framework |
| scikit-learn, numpy, pandas, joblib | Model training, inference, dataset loading, model persistence |
| pytest | Tests |
| gunicorn | Production WSGI server used by the Dockerfile (not imported by the app) |
| anthropic | Official SDK for the optional AI summary; imported only when `ANTHROPIC_API_KEY` is set |
| hypothesis (`requirements-dev.txt`) | Property-based tests only; development-only, and the tests skip without it |

## Security notes

- Input is whitelisted (letters, spaces, hyphens), length-capped (500 chars, 15 symptoms) and
  request size is capped (16 KB).
- All SQL is parameterised; templates auto-escape output, including the AI summary.
- CSRF token on every form POST (including `/summary`); the JSON API instead requires
  `application/json` and is rate-limited (see decisions). `Content-Security-Policy` (no inline
  scripts or styles), `X-Content-Type-Options` and `Referrer-Policy` headers on every response.
- Hidden follow-up fields and Yes/No answers are accepted only if they are known symptom names.
- CSV exports neutralise spreadsheet formulas.
- No secrets in the repo or the Docker image: `SECRET_KEY` and `ANTHROPIC_API_KEY` come from the
  environment. Tests remove `ANTHROPIC_API_KEY` and use a fake client, so they never call the network.
- The container runs as an unprivileged user.
- The confirm step re-derives its offered corrections on the server, so a forged correction is
  ignored; every new POST route (`/edit`, `/saved/delete-all`) is CSRF-protected. Episode names are
  whitelisted and auto-escaped, and the FHIR export is JSON-encoded and served as a download.
- Saved results are scoped to a random anonymous session id; another session cannot read, export or
  delete them, even by guessing ids (tested), and they expire (30 days by default).
- Not in scope (per the brief): authentication and deployment. Without accounts, access to your saved
  results is tied to your browser cookie.

## Safety and limitations

HealthTrack AI is a **demo on synthetic data**. It is not a medical device and gives no diagnosis,
treatment, medication or dosing advice.

- **Safety does not depend on the model.** Red-flag rules and the duration/onset/score rules run on
  their own and can only raise the care level; "self-care" is only ever shown when the user explicitly
  chose Mild and nothing raised it. When nothing can be assessed the advice is "see a doctor".
- **The rules are illustrative, not clinical.** Every threshold and combination was written for this
  demo, with no clinical validation. The vignette set was written by the same author as the rules.
- **Details, age and negations can only make advice more cautious.** Negations and typo
  corrections are never applied without confirmation, and a symptom entered both ways counts as present.
- **One documented exception to "more input never lowers urgency".** The rule-based level never
  falls. But the statistical "unusual combination" guard is not monotonic: adding a symptom can turn a
  case that could not be assessed (floor: see a doctor) into an assessable one, which for a user who chose
  Mild is self-care. Found by property testing; see the decisions.
- **No reassurance wording** and no medication advice appear anywhere. The optional AI summary can
  only reword an already-computed result and cannot decide triage.
- **Confidence is not probability of illness.** Scores are calibrated to the synthetic generator only.
- **Unusual combinations are declined**, but the guard is coarse (about 2% of realistic inputs and
  23% of random ones).
- **Never built, on purpose:** treatment or dosing advice, collecting sex (no condition here is sex-specific), paediatric or pregnancy advice, LLM-decided
  triage, translated red-flag text, voice input, location lookup, or logging symptom text.

## Testing

`python -m pytest` runs 646 tests (hypothesis-based ones need `pip install -r requirements-dev.txt`):

| File | Covers |
|---|---|
| `test_symptoms.py` | Input parsing, synonyms, validation limits, injection-style input |
| `test_model.py` | Dataset loading errors, training report, expected predictions, thresholds, persistence, explanation ordering and filtering |
| `test_followup.py` | Suggestions and their reasons, *Yes* raises and *No* lowers confidence, unmentioned symptoms stay neutral, form handling, describing what an answer changed |
| `test_referrals.py` | Every condition has a specialist, severity parsing and overrides, urgency per severity, red-flag wording, also-relevant specialists, grammar |
| `test_safety.py` | Every red-flag rule, partial combinations, benign input, vocabulary coverage, alert surviving a failed prediction |
| `test_vignettes.py` | The 55 vignettes: every emergency reaches emergency, zero under-triage, metric definitions, the regressions the evaluation found |
| `test_context.py` | Validation of duration/onset/score/age, every context rule and its reason text, below-threshold cases, details never lower urgency |
| `test_interpret.py` | Negation patterns, "no fever but chills", names containing "and", typo suggestions, nothing applied unless confirmed, forged corrections ignored, bad input |
| `test_diary.py` | Episode-name validation, timeline order, merging a day, new/dropped symptoms, matrix |
| `test_accessibility.py` | Markup audit of 15 page states, the auditor catching 17 deliberate defects, WCAG contrast of the real palette |
| `test_properties.py` | Parsers never crash, `csv_safe`, calibration ranking, the rule-based care level never decreases, the documented non-monotonic exception, a regression found by hypothesis |
| `test_events.py` | Log redaction, one event per outcome, a distinctive input never in any log line, `/healthz`, model version and its migration |
| `test_openapi.py` | Contract test of the API against `openapi.json`, generated docs up to date |
| `test_load.py` | A real in-process server under concurrency: no errors, the rate limiter allows exactly its quota |
| `test_fhir.py` | Bundle shape, unconfirmed conditions, no invented codes or identity, references and stable ids, each structural problem caught, hostile text stays data |
| `test_calibration.py` | Temperature scaling and ECE on known data, `metrics.json` schema, "kept version has lower log loss", unusual-combination guard, stale model retrained, `/model` view data |
| `test_insights.py` | Metrics schema, confusion matrix shape and row sums, colour levels |
| `test_saved_results.py`, `test_storage.py` | Filtering, JSON/CSV export, formula-injection guard, SQLite store: owner scoping, expiry boundary, migration of an old database, SQL-injection text stored as plain data |
| `test_api.py`, `test_ratelimit.py` | Every API status code, rate limiting per IP, limiter with a fake clock |
| `test_llm_explainer.py` | Off without a key, what is sent, failures/refusals return nothing, hallucination guard |
| `test_app.py` | Every page and route, CSRF, security headers, oversized requests, save/list/delete, follow-ups, banner, model page, AI summary on demand and escaped, two sessions cannot see or delete each other's results, expiry, privacy page and delete-all |

## Limitations

- The dataset is synthetic, so the model reflects the profiles written in the generator and
  not real epidemiology. Do not use it for real health decisions.
- 50 symptoms and 15 conditions only; unrecognised symptoms are reported and ignored. There is no
  ear, eye or general body-pain symptom, so those cannot be recognised yet.
- Negation and typo reading is English-only and rule-based. The typo cut-off is a judgement call: a
  genuinely different symptom that happens to look like a known one would be offered as a correction
  (never applied without a click), and a badly mangled word gets none.
- The FHIR export is illustrative: it is not validated against any FHIR profile or server, and carries
  no clinical codes.
- Diary days are UTC and entries expire with everything else after 30 days.
- The accessibility checks are structural and dependency-free; they are not axe-core and do not test a
  screen reader or rendered focus behaviour. Playwright/axe was deliberately not added.
- Logs record counts and codes only, which makes some debugging harder, by design.
- The OpenAPI file is JSON, not YAML, and is checked against the API by tests but not by an external
  OpenAPI validator.
- The hand-written symptom profiles were cross-checked against DDXPlus (itself synthetic, not real patients) for
  four conditions: most shared symptoms agree closely, 11 of 28 differ by 0.25 or more (for example my Common Cold
  and Bronchitis profiles omit fever). The gaps are listed in `docs/CROSSCHECK_DDXPLUS.md` and the profiles were
  deliberately not retuned. The raw DDXPlus files are git-ignored and not distributed here.
- The vignette results (100%, 0% under-triage) come from cases written alongside the rules: they
  protect against regressions but are not evidence of real-world safety.
- Calibration and the reliability table describe the synthetic generator, not real patients.
- The UI was exercised in Chrome at 1280px and 578px widths (symptom filter, examples, check,
  explanations, yes/no follow-ups by mouse and keyboard, red-flag banner, save, saved-list filter,
  saved detail, model page, AI summary button and its failure message; no CSP violations or
  horizontal overflow). Exports and every API status code were checked with curl against the
  running server. Chrome would not shrink below about 578px, so the 390px phone layout relies on the
  same CSS but was never rendered at exactly that width. It has not been tested in other browsers or with a screen reader.
- Not verified on the development machine: `docker build` (Docker was not installed; the
  container's gunicorn command was run locally instead), a real GitHub Actions run (no remote
  yet), the test suite on Python 3.10 (scipy's prebuilt 3.10 wheel fails to load on the local
  macOS version; 3.12 and 3.14 pass, and every file parses with the 3.10 grammar), and the AI
  summary with a real API key (the error path was exercised against the real API with an invalid key).

## AI usage

- **Tool:** Claude (Anthropic), used as a coding assistant in a chat interface.
- **What it touched:** it generated the first draft of the project structure, the dataset
  generator, the training/evaluation code, the Flask app, templates, CSS, tests and this README.
- **What was verified or changed afterwards:**
  - Ran the full test suite (60 passing) and an HTTP-level end-to-end flow against a live server.
  - Found and fixed a real bug in review: SQLite `:memory:` gives each connection its own empty
    database, so that option was removed.
  - Tightened two weak tests (one dead line, one assertion that could never fail) and confirmed a
    forged confidence value sent to `/save` is ignored.
  - Compared three models empirically and let the partial-reporting results choose, rather than
    assuming the most complex one was best.

> Edit this section so it matches what you personally reviewed, ran and changed before submitting.

### Factual log of the second AI-assisted session (to edit into your own words)

**Tool:** Claude Code (Anthropic) in VS Code, working in this repository with a browser extension
for UI checks. Each feature was built from a written spec, then reviewed before the next tier.

**Generated by the assistant (one commit per feature, tests in the same commit):**
- UI redesign: wider layout, green hero, filterable symptom grid, counter, examples, print button.
- `SymptomModel.explain` (log-likelihood-ratio explanations) and the "Mostly because of" line.
- `followup.py` (distinguishing yes/no questions, stateless ruled-out list), later fixed so a "No"
  answer updates the scores (it originally changed nothing).
- `referrals.py` (severity selector, "Who to see" card, specialist per condition).
- `safety.py` (red-flag rules as data) and the urgent-care banner.
- `ml/evaluation.py`, `insights.py`, `/model` page with confusion matrix and model card.
- `saved_results.py`, saved detail page, CSV/JSON export with formula-injection guard, `?q=` filter.
- `api.py` and `ratelimit.py` (JSON API, per-IP sliding-window limiter).
- `Dockerfile`, `.dockerignore`, GitHub Actions workflow, `Makefile`.
- `llm_explainer.py` and the on-demand `/summary` route.
- README updates and `docs/DEMO_SCRIPT.md`.
- Third session (a four-feature spec, built and committed one at a time): the vignette evaluation
  (`vignettes.py`, `tests/vignettes.json`, `scripts/evaluate_vignettes.py`) and the rule fixes it
  forced; per-session ownership, expiry, migration and `/privacy`; `context.py` with data-driven
  `ContextRule`s and the "Raised because" display; `ml/calibration.py`, the unusual-combination
  guard, and the reliability table and chart.
- Fourth session (Tier 2 of that spec): `interpret.py` and the confirm page; the age group
  (`ContextRule.age_band`, the plausibility filter); `diary.py`, episodes in storage and the timeline;
  `fhir.py` with its structure check and export route.
- Fifth session (Tier 3 of that spec): `tests/a11y.py` and its tests; `tests/test_properties.py`,
  `scripts/load_test_api.py` and the fix for the under-triage hypothesis found (`base_urgency`,
  `rule_level`); `events.py`, the model version and the richer `/healthz`; `scripts/build_docs.py`,
  `docs/DATASHEET.md`, `docs/MODEL_CARD.md`, `healthtrack/openapi.json` and its contract tests.

**What was run to verify it:**
- The full suite before every commit (60 -> 643 tests passing); suite also run on Python 3.12 in
  an isolated environment.
- Each feature exercised in Chrome on the running app (including keyboard-only Yes/No answers),
  with the console checked for errors and CSP violations.
- Exports, every API status code (200/400/415/422/429) and the rate limit checked with curl.
- `make data` and `make train` reproduced the committed dataset and metrics byte for byte.
- The container's gunicorn start command run locally; workflow YAML parsed.
- The AI summary's error path exercised against the real API with an invalid key (401 handled).
- Claims in this README were checked against the data, e.g. the Hypertension confusion counts.
- Vignette evaluation run before and after the rule fixes (87.5% accuracy and 12.5% under-triage,
  then 100% and 0%); the migration was run on the real development database (a backup was taken
  first); delete-all, the confirmation box and the calibration chart were clicked through in Chrome.
- Tier 2 features were each clicked through in Chrome: the confirm page with a typo and a negation,
  an infant case with a hidden condition, saving two checks into one episode and viewing the
  timeline, the FHIR link, and a fetch of the export that was checked for content type, resource
  types and the "unconfirmed" status.
- Calibration numbers were first explored in a throwaway script, then reproduced by `make train`.
- Tier 3: tab order and focus rings on the home page were checked by hand in Chrome; a mutation check
  (breaking the rule level on purpose) confirmed the property tests fail; the load script was run
  against the live dev server (30 allowed, 60 rate-limited, no errors); the emitted log lines were read
  from the running server to confirm a "private note" in a request never appeared.

**Things the assistant got wrong and corrected in the third and fourth sessions:** several of its own
test assertions (a bin boundary, a threshold case that legitimately triggered another rule, several
that could not fail because of a trailing `or True`, a mocked "never raises" test that did not test
it, a positional hypothesis strategy that bound to a fixture, and a date that landed on "today"), and the
README's claim that Naive Bayes is overconfident here
(the data showed slightly under-confident; the wording now says so).

**Problems found and fixed during the session:** the follow-up "No" button did nothing visible
(MultinomialNB ignores unmentioned symptoms; fixed with an explicit-absence update and a "what
changed" line), a sticky submit button that covered the symptom
counter, a filter button that wrapped under its input, two test assertions that were too broad
or too weak, and title-cased symptom tags ("Loss Of Smell").
