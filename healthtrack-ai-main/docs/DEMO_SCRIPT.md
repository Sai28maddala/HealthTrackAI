# Demo video script (about 9 minutes)

Limit is 10 minutes, webcam on. Lines in quotes are suggestions: say them in your own words.

## Before you record

- Start a clean instance so the saved list is empty:
  `DB_PATH=instance/demo.db make run` and open http://127.0.0.1:5050
- Terminal 2, ready to paste:
  - `make test` (about 20 seconds)
  - `python scripts/evaluate_vignettes.py`
  - `curl -s -H 'Content-Type: application/json' -d '{"symptoms":["fever","cough"]}' http://127.0.0.1:5050/api/predict | python -m json.tool`
- Editor tabs open in this order: `service.py`, `ml/model.py` (`explain`), `safety.py`, `vignettes.py`,
  `followup.py`, `api.py`, `tests/test_vignettes.py`.
- Optional: with an Anthropic key, start with `ANTHROPIC_API_KEY=... DB_PATH=instance/demo.db make run`
  to show the AI summary. Without a key, mention it during the code walkthrough instead.
- Browser zoom ~110% so text is readable in the recording.

## Talk track

| Time | Show | Say | Criteria |
|---|---|---|---|
| 0:00-0:30 | Webcam, home page | "HealthTrack AI lets a patient enter symptoms and get ranked possible conditions with confidence scores, before seeing a provider. Flask, scikit-learn Naive Bayes, SQLite, 643 tests. Synthetic data, not medical advice." | Technical explanation |
| 0:30-1:20 | README request-flow diagram | "Every request goes through one function, `service.run_check`: validate, red-flag rules, detail rules, predict, explain, follow-up questions, who to see. The web form and the JSON API both call it, so they can't drift apart. Dependencies point downwards: parsing has no ML imports, the model knows nothing about Flask, routes are thin." | Technical explanation, Code quality |
| 1:20-2:00 | Submit empty form; then `fever<script>`; then `no chills, hedache, fever` -> confirm page | "Must-have 1: at least one symptom is required, validated on the server, and input is whitelisted. People write 'no chills' and 'hedache', so the app shows how it read that and asks before predicting: I must pick the correction, and a forged one is ignored. Negation can never hide a symptom you also listed." | Requirement coverage, Security |
| 2:00-2:40 | Example "Fever, body aches, chills" -> Check | "Must-have 2: the model ranks conditions with confidence scores, and each one says *why*, straight from the Naive Bayes log-probabilities. The caveat says a score is similarity to demo data, not the chance of illness." | Requirement coverage, Technical explanation |
| 2:40-3:20 | `fever, cough` -> **No** to chills; then **Yes** instead | "Influenza and COVID-19 are almost tied (48 and 45 percent), so the app asks the symptoms that separate them best and says why. No to chills: 73 percent of flu patients have chills, so Influenza drops to 16 and COVID-19 leads with 71; the page says what changed. Yes to chills takes Influenza to 97. A No is real evidence, an unmentioned symptom is not. State lives in the form, not on the server." | Requirement coverage, UX, Technical explanation |
| 3:20-4:00 | `chest pain, shortness of breath` (Mild selected); then `fever, cough, body aches` + Mild + **4 days**; then `severe headache` + **Sudden** | "The model's top answer for chest pain and breathlessness is Hypertension, because it has no heart-attack class. That is why rules sit beside the model: the urgent banner shows whatever it predicts. The optional details can only raise the care level: fever for 4 days lifts a mild case to 'see a doctor', and a sudden severe headache is an emergency. The page lists what raised it. Rules are data, and a property test shows no input ever lowers urgency." | Technical explanation, Security & correctness |
| 4:00-4:40 | `toothache`; then `nosebleed, itching, loss of smell` | "Should-have: graceful handling. Nothing recognised, or an unusual combination the model has never seen: we say so and rank nothing, and it never reads as self-care. I'm honest in the README that this guard is coarse: it catches about a quarter of random combinations." | Requirement coverage, Technical explanation |
| 4:40-5:15 | Terminal: `python scripts/evaluate_vignettes.py` | "55 hand-written cases through the same service layer. The metric that matters is under-triage: telling an emergency to rest. The first run found five under-triaged cases, including fever with severe headache and light sensitivity, and an unset severity being read as mild. I fixed the rules, not the cases. Then property-based testing found one more: extra symptoms made a case 'unusual' and it dropped from urgent to see-a-doctor; fixed, and the one remaining exception is documented. Caveat: I wrote the cases knowing the rules, so this is a regression guard, not clinical validation." | Testing, Technical explanation, Security & correctness |
| 5:15-5:50 | Save into episode "Flu December" -> Diary timeline -> View details -> FHIR download link; footer **Privacy and your data** | "Should-have: save. The server re-predicts on save. Results are private to this browser through a random session id and expire after 30 days; the privacy page says exactly what is stored. An episode is just a name on saved rows, so the diary gets that privacy for free. The FHIR export is illustrative: conditions are 'unconfirmed', no invented codes, and it says it is not a validated profile." | Requirement coverage, Security |
| 5:50-6:40 | **How the model works** page, scroll to the reliability table | "Three models compared on a held-out split, also with 30 percent of symptoms hidden. MultinomialNB wins: BernoulliNB treats an unmentioned symptom as absent. Calibration: one temperature fitted on training data only, kept because log loss and calibration error improved. This table is whether '70 percent' means 70 percent of the time. The temperature is 0.83: the model is slightly under-confident here, because the generator's symptoms are independent, which is exactly Naive Bayes's assumption. This calibrates to my generator, not reality. Hypertension is the weak spot, F1 0.48." | Technical explanation, Documentation |
| 6:40-8:00 | Code walkthrough (below) | | Code walkthrough |
| 8:00-8:35 | Terminal: `make test`; then the curl command | "643 tests: every rule, every API status code, the rate limiter with a fake clock, two sessions unable to see each other's data, the LLM with a fake client so tests never hit the network. CI runs them on every push. The API returns the same analysis as JSON, with proper status codes and rate limiting." | Testing, Requirement coverage |
| 8:35-9:00 | README: Safety and limitations; AI usage | "Security: CSRF on every form, a strict CSP, parameterised SQL, no secrets in the repo or image. Rules are illustrative, not clinical. I used Claude as a coding assistant: the README lists what it generated and what I verified. Biggest limitation: synthetic data, so this is a demo, not a medical tool." | Security, Documentation, Git hygiene |

## Code walkthrough (80 seconds)

1. **`service.py` -> `run_check`** (20 s). "The whole pipeline in one place. Red flags and the
   detail rules run before the model, so a warning shows even if prediction fails. The care level
   is a maximum, so nothing can lower it."
2. **`ml/model.py` -> `explain` and `predict`** (25 s). "Naive Bayes adds log P(symptom | condition)
   per symptom; I subtract the log of the average for the other conditions: a log-likelihood ratio.
   Predict applies explicit 'No' answers as a Bayes update, then the calibration temperature."
3. **`safety.py`** (15 s). "Rules are data, not if-statements. A `ContextRule` must have an onset,
   duration or score condition or its constructor refuses it, and a test checks every rule symptom
   exists in the vocabulary."
4. **`vignettes.py` + `tests/test_vignettes.py`** (10 s). "The hard test: every emergency vignette
   must be triaged as an emergency."
5. **`storage.py`** (10 s). "Every query filters on the owner id; the migration adds the column
   without deleting rows."

If time allows: "`api.py` reuses `run_check`, skips the form CSRF token because it only accepts JSON,
and is rate-limited. `llm_explainer.py` only rewords a finished result and fails silently."

## Criteria checklist

| Criterion (weight) | Where it is covered |
|---|---|
| Requirement coverage (26%) | 1:20-5:50 walks through every Must and Should, then extras |
| Technical explanation (18%) | 0:30 architecture, 3:20 rule layer, 4:40 vignettes, 5:50 calibration and weak spots |
| Code quality & architecture (16%) | 0:30 layering, code walkthrough |
| Code walkthrough (10%) | 6:40-8:00 |
| Testing (9%) | 4:40 vignette evaluation, 8:00 `make test`, test names in the walkthrough |
| Security & correctness (7%) | 1:20 validation, 3:20 safety net and "details only raise", 5:15 privacy and CSV guard, 8:35 |
| Documentation & README (5%) | README diagram at 0:30, model page at 5:50, Safety and limitations at 8:35 |
| Git hygiene (5%) | Optionally show `git log --oneline` at 8:35: one Conventional Commit per feature, no secrets or model files |
| UX & polish (4%) | Throughout: examples, filter, keyboard-accessible follow-ups, print, details form |
