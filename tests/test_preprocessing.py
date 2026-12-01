import pandas as pd
import pytest

from supportiq.nlp.preprocessing import (NEGATIONS, STOPWORDS, clean_series, clean_text,
                                         extract_info, preprocess)


# --------------------------------------------------------------------- negations
@pytest.mark.parametrize("text,must_contain", [
    ("I have not received my refund", ["not", "received", "refund"]),
    ("I haven't received my refund", ["not", "received"]),
    ("I haven’t received it", ["not"]),                 # curly apostrophe
    ("Can't log in", ["not", "log"]),
    ("I cannot log in", ["not"]),
    ("It won't load", ["not", "load"]),
    ("dont charge me again", ["not", "charge", "again"]),  # no apostrophe
    ("I never got it", ["never"]),
    ("No refund yet", ["no", "refund"]),
    ("Nobody replied", ["nobody", "replied"]),
])
def test_negations_are_kept(text, must_contain):
    tokens = preprocess(text).tokens
    for word in must_contain:
        assert word in tokens, (text, tokens)


def test_negation_words_never_in_stopword_list():
    assert not (NEGATIONS & STOPWORDS)


@pytest.mark.parametrize("word", ["bill", "call", "system", "again", "still", "empty", "amount"])
def test_domain_words_kept(word):
    assert word in preprocess(f"the {word} is wrong").tokens


def test_filler_words_removed():
    r = preprocess("The order is in the box and it is for my mother")
    assert {"the", "is", "in", "and", "it", "for", "my"}.isdisjoint(r.tokens)
    assert {"order", "box", "mother"} <= set(r.tokens)
    assert "the" in r.removed_stopwords


def test_stopword_removal_can_be_switched_off():
    assert clean_text("The order is late", remove_stopwords=False) == "the order is late"


# ------------------------------------------------------------------ cleaning steps
def test_lowercase_and_whitespace():
    assert clean_text("  REFUND\n\n   Delayed\t") == "refund delayed"


def test_url_and_email_masked():
    tokens = preprocess("See https://shop.example.com/o?id=5 or www.x.com, mail a.b@example.com").tokens
    assert tokens.count("url_link") == 2 and "email_address" in tokens
    assert not any("example" in t for t in tokens)


def test_phone_and_card_masked():
    out = clean_text("Call +91 98765 43210, card 4111 1111 1111 1111")
    assert "98765" not in out and "4111" not in out and "long_number" in out


@pytest.mark.parametrize("text", ["Charged ₹1,299 twice", "charged $49.99 twice",
                                  "charged Rs. 500 twice", "charged 500 rupees twice"])
def test_money_masked(text):
    assert "money_amount" in preprocess(text).tokens


def test_order_numbers_masked_but_word_order_kept():
    tokens = preprocess("Where is order #482193?").tokens
    assert "order_number" in tokens and "order" in tokens and "482193" not in tokens


def test_order_no_is_not_treated_as_negation():
    r = preprocess("order no: 55512 is late")
    assert "no" not in r.kept_negations and "order_number" in r.tokens


def test_short_numbers_kept_long_numbers_masked():
    tokens = preprocess("Error 500 for 3 days, ref 12345678").tokens
    assert "500" in tokens and "3" in tokens and "long_number" in tokens


def test_punctuation_and_emoji_removed():
    assert clean_text("Help!!! 😡 *** now???") == "help"


def test_unicode_letters_normalised():
    assert clean_text("ｒｅｆｕｎｄ") == "refund"  # full-width characters (NFKC)


# ------------------------------------------------------------------ edge cases
@pytest.mark.parametrize("text", [None, float("nan"), pd.NA, "", "   ", "\n\t"])
def test_empty_input(text):
    r = preprocess(text)
    assert r.is_empty and r.tokens == [] and r.clean_text == ""


def test_only_filler_words_is_flagged_empty():
    r = preprocess("it is the")
    assert r.is_empty and r.tokens == []


def test_non_latin_text_does_not_crash():
    r = preprocess("मेरा ऑर्डर नहीं आया")
    assert r.original == "मेरा ऑर्डर नहीं आया"  # kept intact
    assert isinstance(r.clean_text, str)


def test_very_long_message():
    msg = "My parcel has not arrived. " * 2000
    r = preprocess(msg)
    assert r.tokens.count("not") == 2000 and r.original == msg


def test_original_is_never_modified():
    msg = "I haven't got order #123456, CHARGED ₹999!"
    r = preprocess(msg)
    assert r.original == msg


def test_steps_are_recorded_in_order():
    names = [s.name for s in preprocess("Hello world").steps]
    assert names[0].startswith("Tidy") and names[-1] == "Remove filler words"
    assert len(names) == 7


def test_deterministic():
    msg = "Charged twice for order #482193, haven't got a refund"
    assert clean_text(msg) == clean_text(msg)


def test_clean_series_keeps_index_alignment():
    s = pd.Series({"T9": "Refund delayed", "T2": None, "T5": "Order late"})
    out = clean_series(s)
    assert list(out.index) == ["T9", "T2", "T5"]
    assert out["T9"] == "refund delayed" and out["T2"] == "" and out["T5"] == "order late"


# --------------------------------------------------------------- extracted info
def test_extract_info():
    info = extract_info("Charged ₹1,299 twice for order #482193 three days ago. "
                        "Email me at a@b.com, see https://x.co")
    assert info.order_numbers == ["#482193"]
    assert info.money_amounts == ["₹1,299"]
    assert info.durations == ["three days"]
    assert info.urls == 1 and info.personal_data == ["email"]


def test_extract_info_never_returns_personal_values():
    info = extract_info("call +91 98765 43210")
    assert info.personal_data == ["phone"]
    assert "98765" not in str(info)


def test_extract_info_empty():
    assert extract_info(None).is_empty() and extract_info("hello").is_empty()


def test_sample_dataset_has_no_empty_processed_messages():
    from supportiq import config
    df = pd.read_csv(config.SAMPLE_TICKETS_CSV, dtype=str, keep_default_na=False)
    cleaned = clean_series(df["message"])
    assert (cleaned.str.len() > 0).all()
