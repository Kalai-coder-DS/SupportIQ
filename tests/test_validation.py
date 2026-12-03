import io

import pandas as pd
import pytest

from supportiq import config
from supportiq.data.validation import read_ticket_csv, validate_csv, validate_dataframe

REF = pd.Timestamp("2026-12-01 09:00")


def csv_bytes(text: str) -> bytes:
    return text.strip().encode("utf-8") + b"\n"


def codes(result, severity=None):
    return [i.code for i in result.issues if severity is None or i.severity == severity]


# ------------------------------------------------------------------ file level
def test_valid_minimal_file():
    r = validate_csv(csv_bytes("ticket_id,message\nT1,My order is late"), reference_time=REF)
    assert r.ok and len(r.valid) == 1 and len(r.rejected) == 0
    assert r.valid.loc[0, "message"] == "My order is late"


def test_empty_file():
    r = validate_csv(b"", reference_time=REF)
    assert not r.ok and codes(r) == ["file_empty"]


def test_header_only_file():
    r = validate_csv(csv_bytes("ticket_id,message"), reference_time=REF)
    assert not r.ok and "no_rows" in codes(r)


def test_missing_required_columns():
    r = validate_csv(csv_bytes("id_number,text_body\n1,hello"), reference_time=REF)
    assert not r.ok
    assert "missing_required_columns" in codes(r)
    assert "ticket_id" in r.file_errors[0].message and "message" in r.file_errors[0].message


def test_not_a_csv_binary_garbage():
    r = validate_csv(bytes(range(256)) * 10, reference_time=REF)
    assert not r.ok


def test_file_too_large(monkeypatch):
    df, issues = read_ticket_csv(b"ticket_id,message\n" + b"T,x\n" * 1000, max_mb=0.001)
    assert df is None and issues[0].code == "file_too_large"


def test_too_many_rows():
    df, issues = read_ticket_csv(b"ticket_id,message\n" + b"T,x\n" * 11, max_rows=10)
    assert df is None and issues[0].code == "too_many_rows"


def test_header_aliases_are_mapped():
    r = validate_csv(csv_bytes("Ticket ID,Description,Created At\nT1,Hello there,2026-11-01"),
                     reference_time=REF)
    assert r.ok
    assert r.column_mapping == {"Ticket ID": "ticket_id", "Description": "message",
                                "Created At": "created_at"}


def test_two_columns_mapping_to_same_field_is_an_error():
    r = validate_csv(csv_bytes("ticket_id,message,text\nT1,a,b"), reference_time=REF)
    assert not r.ok and "duplicate_column" in codes(r)


def test_unknown_column_is_warned_not_fatal():
    r = validate_csv(csv_bytes("ticket_id,message,favourite_colour\nT1,hi,blue"),
                     reference_time=REF)
    assert r.ok and "unknown_column" in codes(r, "warning")


def test_leading_zero_ids_preserved():
    r = validate_csv(csv_bytes("ticket_id,message\n00123,hello"), reference_time=REF)
    assert r.valid.loc[0, "ticket_id"] == "00123"


def test_non_utf8_file_falls_back_with_warning():
    data = "ticket_id,message\nT1,Caf\xe9 order missing\n".encode("cp1252")
    r = validate_csv(data, reference_time=REF)
    assert r.ok and "encoding_fallback" in codes(r, "warning")
    assert r.valid.loc[0, "message"] == "Café order missing"


def test_file_like_object_accepted():
    r = validate_csv(io.BytesIO(csv_bytes("ticket_id,message\nT1,hello")), reference_time=REF)
    assert r.ok and len(r.valid) == 1


# ------------------------------------------------------------------- row level
@pytest.mark.parametrize("message,code", [
    ("", "empty_message"),
    ("   ", "empty_message"),
    ("N/A", "empty_message"),
    ("?!?! ...", "no_readable_text"),
])
def test_unusable_messages_are_rejected(message, code):
    df = pd.DataFrame({"ticket_id": ["T1"], "message": [message]})
    r = validate_dataframe(df, reference_time=REF)
    assert len(r.valid) == 0 and len(r.rejected) == 1
    assert code in codes(r, "error")


def test_missing_ticket_id_rejected_and_reported_with_line():
    df = pd.DataFrame({"ticket_id": ["T1", ""], "message": ["ok", "also ok"]})
    r = validate_dataframe(df, reference_time=REF)
    assert list(r.rejected["csv_line"]) == [3]
    assert "Ticket ID is missing" in r.rejected.loc[0, "rejection_reasons"]


def test_exact_duplicate_keeps_first():
    df = pd.DataFrame({"ticket_id": ["T1", "T1"], "message": ["same", "same"]})
    r = validate_dataframe(df, reference_time=REF)
    assert len(r.valid) == 1 and list(r.rejected["csv_line"]) == [3]
    assert "exact_duplicate" in codes(r)


def test_conflicting_duplicate_ids_reject_all_copies():
    df = pd.DataFrame({"ticket_id": ["T1", "T2", "T1"], "message": ["a", "b", "c"]})
    r = validate_dataframe(df, reference_time=REF)
    assert list(r.valid["ticket_id"]) == ["T2"]
    assert sorted(r.rejected["csv_line"]) == [2, 4]


def test_ids_already_in_database_rejected():
    df = pd.DataFrame({"ticket_id": ["T1", "T2"], "message": ["a", "b"]})
    r = validate_dataframe(df, existing_ids={"T2"}, reference_time=REF)
    assert list(r.valid["ticket_id"]) == ["T1"]
    assert "id_already_exists" in codes(r)


def test_nothing_silently_dropped():
    df = pd.DataFrame({"ticket_id": ["A", "", "B", "B", "C"],
                       "message": ["ok", "x", "dup", "other", ""]})
    r = validate_dataframe(df, reference_time=REF)
    assert len(r.valid) + len(r.rejected) == len(df)
    assert r.rejected["rejection_reasons"].str.len().gt(0).all()


@pytest.mark.parametrize("value", ["31/02/2026", "2026-02-31", "yesterday", "11/05/2026"])
def test_invalid_dates_cleared_with_warning(value):
    df = pd.DataFrame({"ticket_id": ["T1"], "message": ["hi"], "created_at": [value]})
    r = validate_dataframe(df, reference_time=REF)
    assert len(r.valid) == 1 and pd.isna(r.valid.loc[0, "created_at"])
    assert "invalid_date" in codes(r, "warning")
    assert value in r.issues[0].message  # original value quoted


def test_valid_dates_parsed():
    df = pd.DataFrame({"ticket_id": ["T1", "T2"], "message": ["a", "b"],
                       "created_at": ["2026-11-01", "2026-11-01 13:45:10"]})
    r = validate_dataframe(df, reference_time=REF)
    assert str(r.valid["created_at"].dtype).startswith("datetime64")
    assert r.valid.loc[1, "created_at"] == pd.Timestamp("2026-11-01 13:45:10")


def test_future_date_cleared():
    df = pd.DataFrame({"ticket_id": ["T1"], "message": ["a"], "created_at": ["2030-01-01"]})
    r = validate_dataframe(df, reference_time=REF)
    assert pd.isna(r.valid.loc[0, "created_at"]) and "future_date" in codes(r)


def test_resolved_before_created_cleared():
    df = pd.DataFrame({"ticket_id": ["T1"], "message": ["a"], "status": ["Closed"],
                       "created_at": ["2026-11-15"], "resolved_at": ["2026-11-10"]})
    r = validate_dataframe(df, reference_time=REF)
    assert pd.isna(r.valid.loc[0, "resolved_at"])
    assert "resolved_before_created" in codes(r)


def test_status_and_channel_normalised():
    df = pd.DataFrame({"ticket_id": ["T1", "T2"], "message": ["a", "b"],
                       "status": ["in progress", "PENDING"], "channel": ["e-mail", "webform"]})
    r = validate_dataframe(df, reference_time=REF)
    assert list(r.valid["status"]) == ["In Progress", "Pending Customer"]
    assert list(r.valid["channel"]) == ["Email", "Web Form"]


def test_unknown_status_cleared_and_unknown_channel_kept():
    df = pd.DataFrame({"ticket_id": ["T1"], "message": ["a"], "status": ["Done?"],
                       "channel": ["Carrier pigeon"]})
    r = validate_dataframe(df, reference_time=REF)
    assert r.valid.loc[0, "status"] is None
    assert r.valid.loc[0, "channel"] == "Carrier pigeon"
    assert {"unknown_status", "unknown_channel"} <= set(codes(r, "warning"))


@pytest.mark.parametrize("raw,expected", [
    ("Payment & Billing", "Payment and Billing"),
    ("refund and returns", "Refund and Returns"),
    ("Technical issue", "Technical Issues"),
    ("Shipping stuff", None),
])
def test_category_normalisation(raw, expected):
    df = pd.DataFrame({"ticket_id": ["T1"], "message": ["a"], "category": [raw]})
    r = validate_dataframe(df, reference_time=REF)
    assert r.valid.loc[0, "category"] == expected


def test_status_inconsistencies_warned():
    df = pd.DataFrame({"ticket_id": ["T1", "T2"], "message": ["a", "b"],
                       "status": ["Open", "Resolved"],
                       "created_at": ["2026-11-01", "2026-11-01"],
                       "resolved_at": ["2026-11-02", ""]})
    r = validate_dataframe(df, reference_time=REF)
    assert {"status_inconsistent", "missing_resolved_at"} <= set(codes(r, "warning"))


def test_long_messages():
    soft = "a" * (config.MESSAGE_SOFT_LIMIT + 1)
    hard = "a" * (config.MESSAGE_HARD_LIMIT + 1)
    df = pd.DataFrame({"ticket_id": ["T1", "T2"], "message": [soft, hard]})
    r = validate_dataframe(df, reference_time=REF)
    assert list(r.valid["ticket_id"]) == ["T1"]
    assert "message_long" in codes(r, "warning") and "message_too_long" in codes(r, "error")
    assert len(r.valid.loc[0, "message"]) == len(soft)  # stored in full, not truncated


def test_unusual_characters_accepted_intact():
    msg = "Great service 😊 — merci! धन्यवाद, 注文が届きません"
    df = pd.DataFrame({"ticket_id": ["T1"], "message": [msg]})
    r = validate_dataframe(df, reference_time=REF)
    assert r.valid.loc[0, "message"] == msg and not codes(r, "error")


def test_non_latin_only_message_is_readable():
    df = pd.DataFrame({"ticket_id": ["T1"], "message": ["注文が届きません"]})
    assert len(validate_dataframe(df, reference_time=REF).valid) == 1


def test_personal_data_warned_but_row_kept():
    df = pd.DataFrame({"ticket_id": ["T1"], "message": ["Email me at a.b@example.com"]})
    r = validate_dataframe(df, reference_time=REF)
    assert len(r.valid) == 1 and "possible_personal_data" in codes(r, "warning")


def test_original_message_not_modified_beyond_trim():
    msg = "  I was NOT refunded!!  "
    df = pd.DataFrame({"ticket_id": ["T1"], "message": [msg]})
    assert validate_dataframe(df, reference_time=REF).valid.loc[0, "message"] == msg.strip()


def test_messy_demo_file_expected_outcome():
    r = validate_csv(config.MESSY_DEMO_CSV, reference_time=REF)
    assert r.ok
    assert r.summary()["rows_read"] == 18
    assert sorted(r.rejected["csv_line"]) == [3, 4, 5, 7, 8, 9, 17, 18]
    assert len(r.valid) == 10


def test_upload_template_is_valid():
    r = validate_csv(config.UPLOAD_TEMPLATE_CSV, reference_time=REF)
    assert r.ok and len(r.rejected) == 0 and not codes(r, "warning")


# ----------------------------------------------------- separators (Phase 11)
def test_semicolon_file_is_read_with_warning():
    r = validate_csv(b"ticket_id;message;channel\nT1;hello, my order is late;Email\n",
                     reference_time=REF)
    assert r.ok and "separator_detected" in codes(r, "warning")
    assert r.valid.loc[0, "message"] == "hello, my order is late"   # comma kept inside text
    assert r.valid.loc[0, "channel"] == "Email"


def test_tab_file_is_read_with_warning():
    r = validate_csv(b"ticket_id\tmessage\nT1\thello\n", reference_time=REF)
    assert r.ok and len(r.valid) == 1 and "separator_detected" in codes(r, "warning")


def test_unrecognised_semicolon_file_gets_a_hint():
    r = validate_csv(b"id_x;text_y\n1;2\n", reference_time=REF)
    assert not r.ok and "semicolons" in r.file_errors[0].message
