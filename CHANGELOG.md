# Changelog

The project was built in 12 phases, each tested before the next began.

| Phase | Scope | Highlights |
|---|---|---|
| 1 | Requirements, architecture, plan | Layered design, technology choices, evaluation strategy (`docs/PHASE1_PLAN.md`) |
| 2 | Dataset, data dictionary, validation | Synthetic 3,000-ticket dataset; CSV schema; validator that never drops rows silently; personal-data scan; data quality report |
| 3 | Storage and ticket management | SQLite with demo/live workspaces; transactional imports; form with double-submit protection; CSV upload; search, filters, status history, notes |
| 4 | NLP preprocessing | Transparent pipeline keeping negations; masking of links, amounts, IDs and personal data; side-by-side view |
| 5 | Category model | Six candidates compared by cross-validation; duplicates removed before splitting; calibrated Linear SVM; hand-written realistic check; model card |
| 6 | Sentiment | VADER with support-specific words, hand-label check; later reframed as *tone of wording* after it scored below a simple baseline |
| 7 | Priority | Transparent points rules with quoted evidence; security override; tone capped at one point; hand-label check |
| 8 | AI replies | Optional Anthropic / OpenAI-compatible drafting; PII masking; risky-promise checks; template fallback; never sent automatically |
| 9 | Dashboard and reports | KPIs and question-led charts with plain-English summaries; checked CSV export; HTML/Markdown report; chart export |
| 10 | UI/UX | Home sample and checklist; *at a glance* summaries and tabs; About split into tabs; WCAG contrast fixes; chart fixes (incomplete weeks, clipped labels, legend order) |
| 11 | Testing and performance | Edge-case fixes (prediction failures, semicolon CSVs, markdown escaping); test traceability; benchmark; 2× faster batch predictions and 80× faster export |
| 12 | Documentation and deployment guidance | Complete README, user guide, architecture and decisions, deployment guide, CI workflow |
