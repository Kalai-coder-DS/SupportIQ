import pytest

from supportiq.data.pii import find_pii, luhn_valid, redact


def kinds(text):
    return [m.kind for m in find_pii(text)]


def test_email_detected():
    assert kinds("write to jane.doe@example.com please") == ["email"]


@pytest.mark.parametrize("phone", ["+91 98765 43210", "9876543210", "(555) 123-4567",
                                   "+44 20 7946 0958"])
def test_phones_detected(phone):
    assert kinds(f"call me on {phone} today") == ["phone"]


def test_valid_card_detected_and_not_double_counted_as_phone():
    assert kinds("my card 4111 1111 1111 1111 was charged") == ["card"]


def test_luhn():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")


@pytest.mark.parametrize("text", [
    "Order #482193 is late",          # 6-digit order number
    "I was charged ₹12,499 twice",    # amount
    "Ticket TKT-100234 still open",   # ticket ID
    "It's been 10 days",
    "",
    None,
])
def test_common_ticket_text_not_flagged(text):
    assert kinds(text) == []


def test_redact():
    out = redact("Call +91 98765 43210 or mail a@b.co, card 4111-1111-1111-1111.")
    assert out == "Call [PHONE] or mail [EMAIL], card [CARD]."


def test_redact_empty():
    assert redact("") == "" and redact(None) == ""
