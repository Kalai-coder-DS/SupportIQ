import pandas as pd
import pytest

from supportiq import config
from supportiq.data.pii import find_pii
from supportiq.data.sample_generator import generate_tickets
from supportiq.data.schema import ALL_COLUMNS, CATEGORIES, RESOLVED_STATUSES
from supportiq.data.validation import validate_dataframe

REF = pd.Timestamp("2026-12-01 09:00")


@pytest.fixture(scope="module")
def df():
    return generate_tickets(n=3000, seed=42)


def test_deterministic():
    a, b = generate_tickets(n=200, seed=7), generate_tickets(n=200, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(generate_tickets(n=200, seed=8))


def test_columns_match_schema(df):
    assert sorted(df.columns) == sorted(ALL_COLUMNS)


def test_passes_validation_without_errors_or_warnings(df):
    r = validate_dataframe(df.astype(str), reference_time=REF)
    assert len(r.valid) == len(df) and len(r.rejected) == 0
    assert r.issues == []


def test_all_categories_present_and_imbalanced(df):
    vc = df["category"].value_counts()
    assert set(vc.index) == set(CATEGORIES)
    assert vc.max() / vc.min() > 3  # deliberately imbalanced


def test_unique_ids(df):
    assert df["ticket_id"].is_unique


def test_resolution_consistency(df):
    created = pd.to_datetime(df["created_at"])
    resolved = pd.to_datetime(df["resolved_at"].replace("", None))
    is_resolved = df["status"].isin(RESOLVED_STATUSES)
    assert resolved[is_resolved].notna().all()
    assert resolved[~is_resolved].isna().all()
    assert (resolved[is_resolved] > created[is_resolved]).all()
    assert (resolved.dropna() <= REF).all()


def test_dates_within_range(df):
    created = pd.to_datetime(df["created_at"])
    assert created.min() >= pd.Timestamp("2026-06-01")
    assert created.max() < pd.Timestamp("2026-12-01")


def test_no_personal_data(df):
    assert not df["message"].map(lambda t: bool(find_pii(t))).any()


def test_no_unfilled_template_slots(df):
    assert not df["message"].str.contains(r"[{}]", regex=True).any()


def test_committed_sample_file_matches_generator(df):
    on_disk = pd.read_csv(config.SAMPLE_TICKETS_CSV, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(on_disk, df.astype(str), check_dtype=False)
