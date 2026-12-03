# Testing

## How to run

```powershell
python -m pytest -q                              # everything (about 45 s with the UI tests)
python -m pytest -q -m "not ui and not slow"     # quick check (a few seconds)
python -m pytest -q -m ui                        # headless Streamlit page tests only
python -m pytest -q tests/test_priority.py       # one area
```

* `ui` tests start the app headlessly with Streamlit's `AppTest`; they need Streamlit installed
  and use a temporary database, so your real data is never touched.
* `slow` tests train a model or run an evaluation script.
* Tests never call a real AI service: the HTTP call is replaced by a fake, and AI settings
  from `.env` are removed during UI tests.
* A few tests are skipped where an optional package (Streamlit, Plotly, vaderSentiment) is not
  installed; on the project's own laptop setup they all run.

## Test files

| File | Area | Tests |
|---|---|---|
| `test_validation.py` | CSV schema and validator | 46 |
| `test_pii.py` | Personal-data detection and masking | 15 |
| `test_sample_generator.py` | Synthetic dataset | 10 |
| `test_repository.py` | SQLite storage, filters, status, notes | 22 |
| `test_ingestion.py` | Form submissions, CSV import, demo data | 19 |
| `test_preprocessing.py` | Text preprocessing and detail extraction | 49 |
| `test_classifier.py` | Category model: training, evaluation, loading, prediction | 24 |
| `test_sentiment.py` | Tone of wording (VADER) | 34 |
| `test_priority.py` | Priority rules | 51 |
| `test_ai.py` | AI replies, safeguards, templates | 51 |
| `test_analytics.py` | Dashboard metrics, enrichment, exports, charts | 40 |
| `test_app_ui.py` | Every page, headless (Streamlit `AppTest`) | 25 |

**Total: 386 tests** (counted with `pytest --collect-only`; parametrised cases count separately).

## Requirement → tests

Every item in the project brief's testing list, and where it is checked.

| Requirement | Where it is tested |
|---|---|
| Valid ticket submission | `test_ingestion::test_valid_submission`, `test_app_ui::test_submit_valid_ticket_is_saved_and_form_cleared` |
| Empty ticket submission | `test_ingestion::test_empty_or_unreadable_submission_rejected`, `test_app_ui::test_submit_empty_ticket_shows_error_and_saves_nothing` |
| Invalid CSV upload | `test_validation::test_empty_file`, `test_not_a_csv_binary_garbage`, `test_file_too_large`, `test_too_many_rows`, `test_ingestion::test_import_refuses_file_with_file_errors` |
| Missing required columns | `test_validation::test_missing_required_columns`, `test_unrecognised_semicolon_file_gets_a_hint` |
| Duplicate ticket IDs | `test_validation::test_exact_duplicate_keeps_first`, `test_conflicting_duplicate_ids_reject_all_copies`, `test_ids_already_in_database_rejected`, `test_repository::test_duplicate_insert_rolls_back_whole_batch`, `test_ingestion::test_reimporting_same_file_imports_nothing`, `test_double_submission_blocked_within_window` |
| Very long text messages | `test_validation::test_long_messages`, `test_preprocessing::test_very_long_message`, `test_classifier::test_very_long_and_unusual_text`, `test_priority::test_long_and_unusual_text`, `test_ai::test_long_message_truncated_before_sending`, `test_repository::test_unicode_and_long_text_round_trip` |
| Unusual characters | `test_validation::test_unusual_characters_accepted_intact`, `test_non_utf8_file_falls_back_with_warning`, `test_preprocessing::test_unicode_letters_normalised`, `test_non_latin_text_does_not_crash`, `test_sentiment::test_empty_or_wordless_text` |
| Missing values | `test_validation::test_unusable_messages_are_rejected`, `test_repository::test_missing_values_stored_as_null_not_invented`, `test_preprocessing::test_empty_input` (incl. NaN / NA), `test_analytics::test_tickets_without_status_or_dates` |
| Prediction errors | `test_classifier::test_prediction_failure_becomes_friendly_error`, `test_predict_empty_text`, `test_analytics::test_enrich_without_model_or_tone` |
| API unavailable | `test_ai::test_errors_are_friendly_and_never_leak_key` (timeout, no connection, 401/404/429/5xx, bad answers), `test_ai_failure_falls_back_to_template`, `test_ai_off_uses_template` |
| Empty dataset | `test_validation::test_header_only_file`, `test_analytics::test_empty_workspace_runs_through_everything`, `test_app_ui::test_each_page_loads_with_empty_database` |
| Database persistence | `test_repository::test_persists_across_new_repository_instances`, `test_init_is_idempotent`, `test_delete_workspace_cascades` |
| Export correctness | `test_analytics::test_valid_export_has_no_problems`, `test_validation_catches_misaligned_exports` (row count, duplicate IDs, swapped messages / priorities / categories), `test_app_ui::test_reports_export_passes_consistency_check` |
| Model loading failure | `test_classifier::test_missing_model_file`, `test_corrupt_model_file`, `test_wrong_object_in_model_file` |
| Filter behaviour | `test_repository::test_search_*`, `test_status_filter_including_not_provided`, `test_channel_and_date_filters_combine`, `test_analytics::test_filters`, `test_app_ui::test_management_lists_demo_tickets` |
| Every page and navigation works | `test_app_ui::test_app_shell_loads`, `test_each_page_loads_with_empty_database`, `test_each_page_loads_in_demo_workspace` |
| Charts use the intended data | `test_analytics::test_category_counts_sorted_by_size_regression`, `test_category_priority_table`, `test_volume_*`, `TestCharts` |
| Results linked to the correct ticket | `test_classifier::test_predict_frame_keeps_ticket_alignment`, `test_sentiment::test_analyse_frame_alignment`, `test_priority::test_score_frame_alignment_and_missing_tones`, `test_analytics::test_enrich_keeps_ticket_alignment`, `test_preprocessing::test_clean_series_keeps_index_alignment` |

## Checking that tests can fail

Several key tests were checked by deliberately breaking the code and confirming they fail:

| Code deliberately broken | Tests that caught it |
|---|---|
| Duplicate-ID check disabled | 2 validation tests |
| De-duplication before the train/test split removed | train/test overlap and metric tests |
| VADER scores overwritten by SupportIQ's words | `test_domain_words_never_override_existing_scores` |
| Tone allowed to add 2 points | 3 priority tests |
| Personal-data masking removed before AI calls | `test_personal_data_masked_before_sending` |
| Export sample re-check disabled | 2 export-alignment tests |

## Bugs found by tests during development

Recorded so the history is honest: a missing customer ID crashed duplicate detection; pandas
turned missing values into the text "nan"/NaN in four places; the "most common category"
sentence named the wrong category; and, in Phase 11, a model that loads but fails while
predicting would have crashed a page (now a clear message).
