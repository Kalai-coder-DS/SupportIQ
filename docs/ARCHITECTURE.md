# Architecture

## Layers

```
┌──────────────────────── UI (Streamlit) ────────────────────────┐
│ app.py · app_pages/*.py · supportiq/ui/ (theme, components)     │
└───────────────────────────────┬─────────────────────────────────┘
                                ▼
┌──────────────────────── Services ───────────────────────────────┐
│ data/ingestion.py (submit, import, demo) · analytics/enrich.py   │
│ analytics/metrics.py · analytics/report.py                       │
└──────┬───────────┬───────────┬───────────┬───────────┬──────────┘
       ▼           ▼           ▼           ▼           ▼
  data/        nlp/        models/     sentiment/  priority/   ai/
  validation   preprocess  classifier  vader       rules       client, suggest
  schema, pii  extract     train                               (optional)
       │                       ▲
       ▼                       │ artifacts/category_model.joblib
┌──────────────────────── Storage ────────────────────────────────┐
│ db/database.py (schema, transactions) · db/repository.py         │
│ SQLite: tickets · import_batches · status_history · notes        │
└─────────────────────────────────────────────────────────────────┘
```

Dependencies point downwards only. Everything below the UI layer is plain Python with no
Streamlit imports, so it is tested directly with pytest; the pages are tested headlessly with
Streamlit's `AppTest`.

## Data flow

1. **Input** — a form submission or CSV upload is validated by the same validator
   (`supportiq/data/validation.py`): required columns, readable text, duplicate IDs (within the file and
   against the database), ISO dates, known statuses/categories, personal-data scan. Rejected rows
   are returned with reasons; nothing is dropped silently.
2. **Storage** — valid rows are inserted in **one transaction** (all or nothing) into the
   `live` workspace; the synthetic sample goes only into `demo`. Every ticket keeps its original
   message unchanged, its source, and its import batch.
3. **Analysis** — for display, `supportiq/analytics/enrich.py` adds category (ML), tone (VADER) and
   priority (rules, with reasons) to the tickets. Results are cached by Streamlit and recalculated
   only when the workspace's data version, the model file or the tone package changes.
4. **Output** — pages show results with source labels and *meaning / why / next step*; the
   dashboard turns them into statistics; reports export them after a consistency check.

## Database

| Table | Purpose |
|---|---|
| `tickets` | One row per ticket; `UNIQUE(workspace, ticket_id)`; original message; optional fields stored as NULL when not provided (never invented) |
| `import_batches` | One row per upload, sample load or form submission: rows read / imported / rejected |
| `status_history` | Every status change with optional reason and time |
| `notes` | Internal notes (never shown to customers) |

`PRAGMA foreign_keys` and WAL mode are on; the schema version is recorded for future
migrations.

## Key decisions

| Decision | Why | Alternatives considered |
|---|---|---|
| Synthetic demo dataset | The best-known public ticket dataset has text unrelated to its labels; another suitable one could not be downloaded in the build environment | Kaggle ticket dataset (rejected), Bitext dataset (unavailable) |
| Hand-written evaluation set kept out of training | Gives a realistic check that the synthetic test set can't | Synthetic test set only (optimistic) |
| No stemming / large NLP libraries | A hand-written stemmer broke words ("charged" → "charg"); NLTK/spaCy add big downloads. Character n-grams were tested instead and didn't help | NLTK, spaCy, custom stemmer |
| Linear SVM, calibrated | Top cross-validated macro-F1 (within noise of logistic regression); calibration gives meaningful confidence | Naive Bayes, logistic regression |
| Tone renamed "tone of wording" | VADER agreed with hand labels less often than always answering "Negative"; it measures emotional wording, not problems | Hiding or removing sentiment |
| Priority as transparent rules, tone capped at +1 | No priority labels to train on; rules are explainable; caps stop angry-but-trivial tickets becoming Critical | ML priority model |
| Priority rules kept as first designed | Changing weights to fit the 48 evaluation tickets would make that check meaningless | Tuning to the evaluation set |
| Analysis calculated, not stored | Always matches the current model and rules; no migrations when models change | `analyses` table |
| AI replies optional, via plain HTTPS | App fully usable without a key; no vendor SDK; PII masked; risky-promise checks | Required AI, vendor SDKs |
| Two colours darkened | Brand teal (4.1:1) and grey (3.7:1) failed WCAG AA for text | Keep exact palette |

## Configuration

`supportiq/config.py` builds every path from the project root (no absolute paths) and reads
optional settings from environment variables / `.env`: database path, upload limits, and AI
provider settings. See `.env.example`.
