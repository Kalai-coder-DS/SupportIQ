# SupportIQ – AI-Powered Customer Support & Ticket Intelligence Platform

SupportIQ helps support teams understand, categorise, prioritise and manage customer support
tickets. It reads each customer message, explains its results in plain English, and keeps a
clear line between **model predictions**, **rule-based outputs**, **statistics** and
**AI-generated suggestions**.

> **Project status:** in active development — Phases 1–11 of 12 are complete.
> Remaining: final documentation and deployment guidance. Pages for those features say so instead of showing made-up
> results.

## What works today

| Area | Feature |
|---|---|
| Data | CSV schema, validator with row-level error reporting (nothing dropped silently), personal-data scan |
| Storage | SQLite database that survives restarts; separate **My tickets** and **Demo data** workspaces |
| Submit Ticket | Single-ticket form with double-submission protection; CSV upload with preview, rejected rows and warnings |
| Ticket Management | Search, filters, ticket details, status changes with history, internal notes |
| Analyse Ticket | Step-by-step text preprocessing view, extracted details, and an explained **category prediction** with confidence |
| Category model | TF-IDF + linear models compared with cross-validation; honest test and real-world-style evaluation (see below) |
| Tone of wording | Rule-based sentiment (VADER word list + a few support-specific words), with the words that drove each result |
| Priority | Transparent points system (Low / Medium / High / Critical) that quotes the words behind every point; security and fraud reports are always Critical |
| Analytics Dashboard | KPIs, predicted categories, priority, tone, volume over time, urgent categories, common phrases and team figures — with filters, a plain-English summary under every chart and a table view |
| Reports | Analysed tickets as CSV (checked against the source before download), summary report (HTML / Markdown) and interactive chart export |
| Suggested replies | Optional AI-drafted reply (Anthropic or OpenAI-compatible), with personal data masked and risky promises flagged; rule-based templates when AI is off. Never sent automatically |
| Demo data | 3,000 **synthetic** tickets across 8 categories, generated with a fixed seed |

## Tech stack

Python · pandas · NumPy · scikit-learn · Streamlit · Plotly · SQLite · pytest
Charts use Plotly. Sentiment uses the VADER word list (`vaderSentiment`). Everything runs on a normal laptop
CPU — no GPU or large model downloads.

## Project structure

```
app.py                  Streamlit entry point and navigation
app_pages/              One file per page
supportiq/
  config.py             Paths and limits (no absolute paths)
  data/                 Schema, validation, PII scan, ingestion, synthetic data generator
  db/                   SQLite schema and repository (all database access)
  nlp/                  Text preprocessing and detail extraction
  sentiment/            Rule-based sentiment (VADER) with explanations
  priority/             Rule-based priority points system
  ai/                   Optional AI reply drafting, safeguards and templates
  analytics/            Dashboard metrics, charts and report exports
  models/               Category model training, evaluation and prediction
  ui/                   Theme, shared components, app state
scripts/                Build sample data, data quality report, train the category model
artifacts/              Trained model, its measured metrics and model card
data/sample/            Synthetic demo data, upload template, practice file with errors
data/eval/              Hand-written evaluation tickets (never used for training)
data/test_upload/       Realistic tickets for trying the CSV upload
docs/                   Architecture plan, data dictionary, data quality report
tests/                  pytest suite, including headless Streamlit UI tests
```

## Getting started (Windows)

```powershell
# 1. Create and activate a virtual environment (Python 3.11 or 3.12)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) rebuild the sample data and quality report
python scripts\build_sample_data.py
python scripts\data_quality_report.py

# 4. (Optional) retrain the category model (about 10 seconds)
#    and check sentiment against hand labels
python scripts\train_model.py
python scripts\evaluate_sentiment.py
python scripts\evaluate_priority.py

# 5. Run the tests (all, or the quick set in a few seconds)
python -m pytest -q
python -m pytest -q -m "not ui and not slow"

# 6. Start the app (opens http://localhost:8501)
streamlit run app.py
```

On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

## Using the app

1. **Try the demo:** in the sidebar choose *Demo data (synthetic)* and click *Load demo data*.
2. **Add your own tickets:** *Submit Ticket* → type a ticket, or upload a CSV
   (`data/test_upload/realistic_test_tickets.csv` is a ready-made example).
3. **Manage tickets:** *Ticket Management* → search, open a ticket, change its status, add notes.
4. **Analyse a message:** *Analyse Ticket* → pick an example → *Analyse* (category, tone, priority, suggested reply).
5. **See the big picture:** *Analytics Dashboard* (use the filters above the charts), then *Reports* to download the analysed tickets, a summary report or the charts.

CSV uploads need only `ticket_id` and `message`; dates use `YYYY-MM-DD [HH:MM[:SS]]`.
See `docs/data_dictionary.md` for every column and validation rule.

## Optional AI replies

The app works fully without an AI service: replies then come from rule-based templates, clearly
labelled as such. To switch AI drafting on, copy `.env.example` to `.env` and set:

```
SUPPORTIQ_LLM_PROVIDER=anthropic        # or: openai (also OpenAI-compatible services)
SUPPORTIQ_LLM_API_KEY=your-key-here
SUPPORTIQ_LLM_MODEL=                    # required for openai
```

`.env` is git-ignored, so the key is never uploaded. Safeguards: nothing is sent until an agent
clicks *Draft a reply*; emails, phone and card numbers are masked first and customer/ticket IDs
are not sent; the AI is told not to promise refunds, dates, amounts or actions; every draft is
checked by fixed rules for risky promises; failures and timeouts fall back to a template with
the reason shown; drafts are never sent to customers automatically.

## Design and accessibility

- **Calm Intelligence** theme. Two colours were darkened for readability (WCAG AA): the teal
  used for buttons and links is `#0B7A7C` (white text 5.1:1; the brand `#0F8B8D` is 4.1:1) and
  secondary text is `#5F6A6D` (5.2:1 on the background; `#778184` was 3.7:1).
- Every result carries a source label (ML model · Rule-based · Statistic · AI suggestion ·
  Template · Synthetic) and answers *what it means / why / what to do next*.
- Chart colours were checked with a palette validator; every chart has a plain-English
  summary and a data-table view; incomplete weeks are drawn as hollow points and left out of
  averages.
- First-time guidance: a one-click sample on Home, a getting-started checklist, step
  indicators, friendly empty states, and technical details kept on the About page's tabs.

## Testing and performance

- **386 tests** (pytest), including headless tests of every Streamlit page. Every item in the
  brief's testing list is mapped to the tests that check it in `docs/TESTING.md`.
- `python scripts/benchmark.py` measures each step on 1,000 / 10,000 / 50,000 synthetic tickets
  and writes `docs/PERFORMANCE.md` for your machine. In the build environment (2 CPUs),
  analysing 50,000 tickets took about 3 s for categories and 4 s for priority; dashboard
  figures take well under a second once the analysis is cached.

## Data

The demo dataset is **synthetic**: it was generated by a program and does not represent any
real business or customer. Its text is more regular than real tickets, so model scores on it
will be optimistic; a separate set of hand-written tickets is used as a realistic check.
Patterns such as volumes and resolution times are generator assumptions, not insights.
Details: `docs/data_dictionary.md` and `docs/data_quality_report.md`.

## Category model results

Measured by `scripts/train_model.py` (details in `artifacts/model_card.md` and the
*Technical insights* section of the About page):

| Evaluation | Tickets | Accuracy | Macro-F1 |
|---|---|---|---|
| Held-out test set (synthetic) | 581 | 96.6% | 96.1% |
| Hand-written, more realistic tickets (never used for training) | 48 | 77.1% | 75.8% |

The drop from the synthetic test set to hand-written tickets is expected: synthetic text is far
more regular than real messages. The hand-written figure is the better guide, but with only
48 tickets it is a rough estimate. Duplicates were removed before the train/test split,
and only the message text is used as input.

## Sentiment check

Sentiment is rule-based (VADER), so there is no training score. `scripts/evaluate_sentiment.py`
compares it with sentiment labels written by hand for the 48 evaluation tickets
(`data/eval/sentiment_labels.csv`, rules in `data/eval/SENTIMENT_LABEL_GUIDE.md`).
Measured result:

| Setting | Agreement with hand labels |
|---|---|
| VADER + SupportIQ support words (used in the app) | 43.8% (21 of 48) |
| VADER alone | 39.6% (19 of 48) |
| Always answering "Negative" (for comparison) | 62.5% (30 of 48) |

VADER scores emotional wording, but most support tickets describe a problem calmly, so it often
calls them neutral, or positive when they are polite. It agrees with a person **less often than
always answering "Negative"**. The app therefore calls it *tone of wording*, shows this result on
the About page, and never uses it to decide urgency. A real improvement would need a model
trained on many real labelled tickets. With one annotator, 48 tickets and only one positive
example, these figures are a rough indication.

## Priority check

Priority is a transparent points system (`supportiq/priority/rules.py`): money taken or owed +2,
service not working +2, repeated contact +2, stated urgency +2, deadline +1, waiting 3+ days +1,
strongly negative wording +1 at most. 0–1 Low · 2–3 Medium · 4–5 High · 6+ Critical; possible
security or fraud reports are always Critical. Every point is shown with the words that triggered it.

`scripts/evaluate_priority.py` compares the rules with priority labels written by hand
**before** the rules (`data/eval/priority_labels.csv`). First measurement (without the tone score):
**54.2% exact agreement**, **97.9% within one level**, both Critical tickets found; always
answering "Medium" would agree 37.5%. 21 of the 22 disagreements rate the ticket **one level
lower** than the hand label: a single strong problem (money or service) reaches only Medium, and
damaged or wrong products have no rule yet. The same person wrote the labels and the rules, so
this is a consistency check, not proof the rules suit a real support team.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Requirements, architecture, folder structure | ✅ Done |
| 2 | Dataset, data dictionary, validation | ✅ Done |
| 3 | SQLite storage, ingestion, ticket management, app shell | ✅ Done |
| 4 | NLP preprocessing pipeline | ✅ Done |
| 5 | Ticket category classification (TF-IDF + linear models, honest evaluation) | ✅ Done |
| 6 | Sentiment analysis (rule-based, labelled as such) | ✅ Done |
| 7 | Transparent priority and urgency scoring | ✅ Done |
| 8 | Optional AI response suggestions with safe fallback | ✅ Done |
| 9 | Analytics dashboard and reports | ✅ Done |
| 10 | UI/UX refinement | ✅ Done |
| 11 | Testing, debugging, performance | ✅ Done |
| 12 | Documentation and deployment | Planned |

The full plan is in `docs/PHASE1_PLAN.md`.

## Limitations (current)

- Tone of wording is a weak signal on support tickets (see *Sentiment check*); it is never used to decide urgency.
- Priority rules rate many tickets one level lower than a person would, and have no rule yet for damaged or wrong products (see *Priority check*).
- The category model is trained on synthetic data; retrain on real labelled tickets before relying on it.
- Text processing is designed for English.
- Detail extraction (order numbers, amounts) uses fixed patterns and can miss unusual formats.
