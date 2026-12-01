# SupportIQ — Phase 1: Requirements, Architecture & Development Plan

Status: **approved** · Prepared 1 Dec 2026 · Decisions recorded in section 11

---

## 0. Target environment

| Item | Detail | Impact on design |
|---|---|---|
| Laptop | Intel Core i5, 16 GB RAM, Intel integrated graphics, limited storage | CPU-only models; no GPU libraries |
| Python | 3.12 in a project virtual environment (`.venv`) | Wide prebuilt-wheel support on Windows |
| Footprint | A few hundred MB for the virtual environment (Streamlit and PyArrow are the largest), a small model file | No PyTorch, transformers or large NLP model downloads |

Every model in this plan is a CPU-only scikit-learn or lexicon model. Real sizes and training
times are measured and reported in each phase rather than estimated.

---

## 1. Technology choices

| Need | Choice | Why — and what was rejected |
|---|---|---|
| UI | **Streamlit** (multipage via `st.navigation`) | Fastest path to a polished data app in pure Python; built-in caching; headless page tests via `streamlit.testing.v1.AppTest`. Dash/Flask add work with no clear benefit here. |
| Data | **pandas, NumPy** | Required anyway. |
| Classification | **scikit-learn** (TF-IDF + linear models) | Trains in seconds on CPU, interpretable (top weighted words per class), small artefacts. |
| Text preprocessing | **Custom regex pipeline + scikit-learn's stopword list with negations restored** | NLTK needs corpus downloads; spaCy + a model adds tens of MB. For TF-IDF on short tickets, lemmatisation usually adds little. Word-variant handling is tested in Phase 5 (character n-grams) instead of adding NLTK. |
| Sentiment | **VADER** (`vaderSentiment`, ~100 KB, lexicon-based) | Designed for short informal text, handles negation ("not happy") and intensifiers, no model download. Labelled in the UI as **rule-based**. Transformer sentiment models rejected (hundreds of MB, slow on CPU). |
| Charts | **Plotly** | Interactive, themeable, exports PNG/HTML. |
| Storage | **SQLite** (stdlib) | Zero install, survives restarts, enough for tens of thousands of tickets. |
| Model persistence | **joblib** | Standard for scikit-learn pipelines. |
| Optional AI | **Plain HTTPS calls via `requests`** behind a small provider interface | No vendor SDK dependency; app works fully with no key set. |
| Config / secrets | `config.py` + `.env` (python-dotenv) + `.env.example` | No hard-coded keys or absolute paths. |
| Tests | **pytest** + Streamlit `AppTest` | Unit, integration and UI smoke tests, run with real output shown. |

Final dependency list (target): `streamlit, pandas, numpy, scikit-learn, plotly, vaderSentiment, joblib, python-dotenv, requests, pytest` (+ `kaleido` only if static chart export is wanted).

---

## 2. Architecture

Four layers, one-way dependencies (UI → services → core → storage). Core modules never import Streamlit, so they're testable without a browser.

```
┌──────────────────────────── UI LAYER (Streamlit) ────────────────────────────┐
│ Home │ Submit │ Analyse │ Manage │ Dashboard │ Reports │ About  + components  │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────── SERVICE LAYER (orchestration) ───────────────────────┐
│ pipeline.analyse_ticket()  ·  ingestion service  ·  report builder           │
└──────┬───────────┬────────────┬────────────┬────────────┬────────────────────┘
       ▼           ▼            ▼            ▼            ▼
   Validation   NLP prep    Classifier    Sentiment    Priority     AI client
   (schema)     (regex)     [ML model]    [rule-based] [rule-based] [AI, optional]
       │                        ▲
       │                 artifacts/model.joblib + metrics.json (from offline training script)
       ▼
┌──────────────────────────── STORAGE (SQLite) ────────────────────────────────┐
│ tickets · analyses (versioned) · notes · status_history · import_batches      │
└───────────────────────────────────────────────────────────────────────────────┘
```

**Result provenance — every output carries a source tag shown as a badge in the UI:**

| Badge | Used for |
|---|---|
| `ML model` | Category prediction + model probability |
| `Rule-based` | Sentiment (VADER), priority score, urgency signals, keyword extraction |
| `Statistic` | Dashboard counts, averages, distributions |
| `AI suggestion` | LLM draft replies — always "Draft — not sent" |

---

## 3. Folder structure

```
supportiq/
├── app.py                      # entry point: theme, navigation, shared state
├── pages/                      # one thin file per page (UI only)
│   ├── home.py  submit_ticket.py  analyse_ticket.py  ticket_management.py
│   ├── dashboard.py  reports.py  about.py
├── supportiq/                  # application package (no Streamlit imports except ui/)
│   ├── config.py               # paths (relative to project root), thresholds, env vars
│   ├── pipeline.py             # analyse_ticket(): preprocess → classify → sentiment → priority
│   ├── data/      schema.py  validation.py  ingestion.py  sample_generator.py
│   ├── nlp/       preprocessing.py  keywords.py
│   ├── models/    train.py  classifier.py  evaluation.py
│   ├── sentiment/ vader.py
│   ├── priority/  rules.py  signals.py
│   ├── ai/        client.py  prompts.py  redaction.py  fallback.py
│   ├── analytics/ metrics.py  charts.py
│   ├── db/        database.py  repository.py
│   ├── reports/   export.py
│   └── ui/        theme.py  components.py  explanations.py
├── scripts/       train_model.py  build_sample_data.py
├── data/
│   ├── sample/    sample_tickets.csv  upload_template.csv      # committed, synthetic, labelled as such
│   ├── raw/       (public dataset — git-ignored)
│   └── eval/      handwritten_eval_set.csv                     # small realistic check set
├── artifacts/     classifier.joblib  metrics.json  model_card.md
├── db/            supportiq.db  (git-ignored, created on first run)
├── tests/         test_validation.py  test_preprocessing.py  test_classifier.py  test_sentiment.py
│                  test_priority.py  test_ai_fallback.py  test_db.py  test_export.py  test_pages.py
├── docs/          data_dictionary.md  architecture.md
├── .streamlit/config.toml      # Calm Intelligence palette
├── requirements.txt  README.md  .gitignore  .env.example
```

---

## 4. Data flow

**Single ticket:** form → validation (non-empty, length cap, ID uniqueness, content hash to block double-submit) → save raw ticket → `analyse_ticket()` → preprocessing (original kept untouched) → classifier (category + probability; below a confidence threshold → "Needs review / Other") → VADER (score + label) → priority rules (score + list of contributing factors) → save analysis with `model_version` and timestamp → results page with meaning / why / next step → optional AI draft on request.

**CSV upload:** read with size/row limits → schema check (required columns, types, dates) → row-level checks (missing message, duplicate IDs inside the file and against the DB, invalid dates) → preview with a **rejected-rows table and downloadable error report** (nothing dropped silently) → user confirms import → batch analysis (vectorised, cached) → stored with an `import_batch_id`.

**Demo vs own data:** tickets live in a `demo` or `live` workspace and carry a `source` field (`sample` / `upload` / `form`); a sidebar toggle switches workspaces, so demo data never mixes into real analytics.

**Export:** joins tickets ↔ latest analysis on `ticket_id`, validated by an alignment check (same row count, no orphan IDs) before download.

---

## 5. Feature list (mapped to the required modules)

| Module | Delivered as |
|---|---|
| A Home | Explainer, workflow diagram (Message → Processing → Analysis → Priority → Action → Analytics), glossary tooltips, "Try a sample ticket" button |
| B Submit & data | Ticket form, CSV upload, schema guide, template download, validation report |
| C Preprocessing | Side-by-side original vs processed, each step explained, negations preserved |
| D Classification | Category + probability + top influencing words + link to model performance |
| E Sentiment | Positive/Neutral/Negative + compound score, labelled rule-based, limitations shown |
| F Priority | Critical/High/Medium/Low + points breakdown per factor |
| G AI drafts | Editable draft, "not sent" label, guardrails, offline fallback template |
| H Dashboard | ≤5 KPI cards, category/sentiment/priority distributions, volume over time, top issues, channel/department views, filters, plain-English captions |
| I Management | Search, filters, detail view, status edits with history, internal notes |
| J Reports | Analysed CSV, summary report (HTML/Markdown), chart export |
| Technical Insights | Separate expandable area: pipeline details, confusion matrix, per-class metrics |

---

## 6. Dataset strategy

**Rejected — Kaggle "Customer Support Ticket Dataset" (suraj520):** the ticket text is templated (e.g. "I'm having an issue with the {product_purchased}") and unrelated to its labels — a "Billing inquiry" can carry the subject "Hardware issue". A classifier trained on it would learn noise.

**Considered — Bitext Customer Support dataset (Hugging Face):** ~27K English utterances, 27 intents, CDLA-Sharing-1.0 licence. It has no Technical Issues examples, weak Subscription coverage, and no dates or statuses. It could not be downloaded in the build environment, so it was not used. It can be added later through `data/raw/`.

**Used — SupportIQ synthetic dataset:** 3,000 tickets generated with a fixed seed by `supportiq/data/sample_generator.py`, covering all 8 categories plus clearly labelled synthetic operational fields (dates, status, channel, department, resolution time). See `docs/data_dictionary.md` for its limitations. A separate set of 48 hand-written, messier tickets (`data/eval/handwritten_eval_set.csv`) is kept out of training and used only as a realistic check.

**Data quality checks (Phase 2, with real output):** missing values, exact and near-duplicate utterances, empty text, label consistency, class balance, placeholder handling, PII scan (emails, phones, card-like numbers), and leakage.

---

## 7. Model selection & evaluation strategy

- **Candidates:** majority-class dummy (floor), TF-IDF + Multinomial/Complement Naive Bayes, TF-IDF + Logistic Regression, TF-IDF + Linear SVM (calibrated if probabilities are needed). Word 1–2-grams; character n-grams tested as a variant.
- **Leakage control:** deduplicate normalised text **before** splitting; TF-IDF fitted inside a `Pipeline` so it only sees training folds; template-generated variants are near-duplicates, so a split grouped by text similarity is also reported.
- **Protocol:** stratified 80/20 hold-out (fixed seed) → 5-fold stratified CV on the 80 % for model choice and tuning → **one** final test-set evaluation. Training scores never reported as test scores.
- **Metrics:** accuracy, macro and weighted precision/recall/F1, per-class report, confusion matrix — with an explanation of why accuracy misleads under imbalance.
- **Reality check:** a small hand-written evaluation set (~100 messy, realistic tickets, written separately from training data and labelled as synthetic) to show how much performance drops on text that doesn't look like Bitext. Both numbers reported side by side.
- **Low confidence:** if the top probability is below a threshold chosen on validation data, the result is "Uncertain — please review" rather than a confident wrong label.
- **Explainability:** top positively-weighted terms for the predicted class shown under "Why".

**Sentiment:** VADER, standard ±0.05 thresholds. The datasets have no sentiment labels, so no accuracy figure can be published for the full data; agreement is reported on a small hand-labelled set, clearly flagged as small-sample.

**Priority (rule-based, configurable weights):**

| Signal | Example triggers | Points |
|---|---|---|
| Security / fraud | hacked, unauthorised charge, fraud | → **Critical** override |
| Financial impact | charged, paid, double charge, refund not received | +2 |
| Service interruption | can't log in, not working, locked out, down | +2 |
| Repeated contact | contacted twice, again, still no response | +2 |
| Explicit urgency | urgent, ASAP, immediately, today | +2 |
| Elapsed time | "3 days", "a week" | +1 |
| Strong negative tone | VADER compound ≤ −0.5 | +1 (capped) |

Bands: 0–1 Low · 2–3 Medium · 4–5 High · ≥6 Critical. Tone is worth at most 1 point, so **an angry message about a trivial issue can't become Critical, and a polite message about a payment failure still scores High**. Weights tuned against hand-written cases in Phase 7. The example ticket (payment + 3 days + contacted twice, no reply) would score ~5–6 → High/Critical.

**AI drafts:** off by default; enabled only when a key is in `.env`. PII redacted before sending (emails, phones, card-like numbers, IDs). System prompt forbids inventing refunds, dates or policies and requires escalation wording for Critical tickets. Timeout + error handling → template fallback. Draft is editable and labelled "Suggested — not sent".

---

## 8. Development phases

| Phase | Output | Done when |
|---|---|---|
| 1 | This plan | Approved |
| 2 | Dataset load, mapping, data dictionary, quality report, CSV schema & validator | Quality report generated from real data; validator tests pass |
| 3 | SQLite layer, ingestion, ticket CRUD, app shell + Submit page | Persistence survives restart; duplicate tests pass |
| 4 | Preprocessing pipeline + side-by-side view | Negation/URL/empty-text tests pass |
| 5 | Classifier training script, evaluation, model card | Real CV + test metrics saved and displayed |
| 6 | VADER sentiment + explanations | Unit tests + hand-labelled agreement reported |
| 7 | Priority engine + factor breakdown | Rule tests incl. polite-critical / angry-trivial cases |
| 8 | AI client, redaction, fallback | Works with no key, bad key, timeout (mocked) |
| 9 | Dashboard + reports/export | Chart-data tests; export alignment test |
| 10 | Theme, explanations, tooltips, empty states | Page-by-page review with screenshots |
| 11 | Full test suite, edge cases, timings | All tests run with output shown; timings measured |
| 12 | README, deployment guide, GitHub prep | Docs complete; deployment claimed only if actually done |

Each phase ends with: what was built, files changed, how to run, test output and limitations, followed by an approval checkpoint.

---

## 9. Testing strategy

- **Unit (pytest):** validation, preprocessing, classifier load/predict, sentiment, priority rules, redaction, DB repository, export.
- **Integration:** `analyse_ticket()` end to end; CSV → DB → dashboard metrics; export ↔ ticket-ID alignment.
- **UI smoke tests:** Streamlit `AppTest` runs every page headlessly, clicks main buttons, asserts no exceptions.
- **Edge cases (from the requirements):** empty ticket, invalid CSV, missing columns, duplicate IDs, 50K-character text, emoji/unusual Unicode, missing values, empty dataset, corrupted/missing model file, API down/timeout, DB persistence after restart, filter combinations returning zero rows.
- **Performance:** measured timings for training, single-ticket analysis and a 10K-row batch, reported as measured.

---

## 10. Deployment (Phase 12, guidance)

Streamlit Community Cloud (free) fits the app's size. Caveat: its filesystem is not persistent, so SQLite resets on restart — fine for a demo seeded from sample data, not for real use. The guide will cover that and alternatives (Hugging Face Spaces with persistent storage, or a hosted Postgres).

---

## 11. Decisions

1. **Execution environment.** Data, NLP, ML and storage logic are developed and tested with pytest; the Streamlit app is run and checked on the target laptop.
2. **Dataset.** A clearly labelled synthetic dataset is used (section 6), plus a separate hand-written evaluation set that is never used for training.
3. **AI provider.** To be decided in Phase 8. The app must work fully without one (template fallback).
4. **Existing files.** None — the project started from an empty folder.
