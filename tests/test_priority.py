import json
import subprocess
import sys

import pandas as pd
import pytest

from supportiq import config
from supportiq.priority.rules import LEVELS, score_frame, score_priority


def keys(result):
    return [f.key for f in result.factors]


# ------------------------------------------------------- the brief's key requirements
def test_brief_example_is_high_with_reasons():
    r = score_priority("I paid for my order three days ago, but I still haven't received it. "
                       "I have contacted support twice, but nobody has responded.")
    assert r.level == "High" and r.score == 5
    assert set(keys(r)) == {"financial", "repeated", "waiting"}


def test_polite_message_about_serious_problem_is_critical():
    r = score_priority("Hello, I hope you are well. I noticed a payment on my card that I "
                       "did not make. Kind regards.", tone_compound=0.6)
    assert r.level == "Critical" and r.override


def test_angry_message_about_trivial_issue_stays_low():
    r = score_priority("This is the WORST!!! Why is your logo blue?!", tone_compound=-0.9)
    assert r.level == "Low" and r.score == 1 and keys(r) == ["tone"]


def test_tone_adds_at_most_one_point():
    calm = score_priority("I was charged twice", tone_compound=0.0)
    furious = score_priority("I was charged twice", tone_compound=-1.0)
    assert furious.score - calm.score == 1


def test_positive_tone_never_lowers_priority():
    a = score_priority("I was charged twice, please help ASAP", tone_compound=0.9)
    b = score_priority("I was charged twice, please help ASAP", tone_compound=None)
    assert a.score == b.score and a.level == b.level == "High"


# ------------------------------------------------------------------- bands
@pytest.mark.parametrize("text,level", [
    ("Do you deliver to Guwahati?", "Low"),                               # 0
    ("I was charged twice", "Medium"),                                    # 2
    ("I was charged twice. Please refund ASAP", "High"),                  # 4
    ("I was charged twice and the app is not working. I already contacted you. Urgent!",
     "Critical"),                                                         # 8
])
def test_bands(text, level):
    assert score_priority(text).level == level


def test_levels_order():
    assert LEVELS == ["Low", "Medium", "High", "Critical"]


# -------------------------------------------------------------- each rule
@pytest.mark.parametrize("text,key", [
    ("Rs 2,499 got debited but no order was created", "financial"),
    ("refund came only 600 but i paid 899", "financial"),
    ("I have not received my refund", "financial"),
    ("why is there a convenience fee on my bill", "financial"),
    ("I can't log in to my account", "service"),
    ("The app crashes when I open the cart", "service"),
    ("search not working", "service"),
    ("the verification mail never came", "service"),
    ("This is my third email about this", "repeated"),
    ("I already contacted you yesterday", "repeated"),
    ("nobody has replied", "repeated"),
    ("Please fix this immediately", "urgency"),
    ("Need it by Friday", "deadline"),
    ("It is for my daughter's birthday", "deadline"),
    ("It has been two weeks", "waiting"),
    ("Out for delivery since Saturday", "waiting"),
])
def test_individual_rules(text, key):
    assert key in keys(score_priority(text))


@pytest.mark.parametrize("text", ["I ordered it 2 days ago", "reset it 10 minutes ago",
                                  "an hour ago"])
def test_short_waits_do_not_count(text):
    assert "waiting" not in keys(score_priority(text))


@pytest.mark.parametrize("text", [
    "Someone has made a purchase of $120 on my card. I did not do this.",
    "I think my account has been hacked",
    "There are orders on my account that I didn't place.",
    "Got an email that my password was changed but I didn't change it.",
    "I got a login alert from a device I don't own",
    "There is a charge that I do not recognise",
])
def test_security_override(text):
    assert score_priority(text).level == "Critical"


@pytest.mark.parametrize("text", [
    "I did not place the order on time, can I still get the discount?",
    "I did not make it to the store, can you deliver instead?",
    "I changed my password and now I can log in fine, thanks",
    "Will you automatically charge my card after the free trial?",
])
def test_no_false_security_or_money_alarm(text):
    r = score_priority(text)
    assert r.level in {"Low", "Medium"} and not r.override


def test_not_urgent_suppresses_urgency_and_explains():
    r = score_priority("Not urgent, but can you tell me today how to change my email?")
    assert "urgency" not in keys(r) and r.notes and r.level == "Low"


def test_evidence_is_quoted_from_the_message():
    msg = "Hi, I was CHARGED TWICE for my order."
    r = score_priority(msg)
    ev = r.factors[0].evidence.strip("…").strip()
    assert ev in msg.lower()


def test_tone_not_checked_flag():
    assert score_priority("hello", None).tone_checked is False
    assert score_priority("hello", 0.1).tone_checked is True


@pytest.mark.parametrize("text", [None, "", "   ", "!!!"])
def test_empty(text):
    r = score_priority(text)
    assert r.is_empty and r.level is None


def test_long_and_unusual_text():
    assert score_priority("charged twice 😡 " * 3000).level == "Medium"
    assert score_priority("मेरा ऑर्डर नहीं आया").level == "Low"


def test_score_frame_alignment_and_missing_tones():
    df = pd.DataFrame({"ticket_id": ["Z", "A", "M"],
                       "message": ["I was charged twice", "", "hacked account"]})
    out = score_frame(df, tone_scores=[float("nan"), None, -0.9])
    assert list(out["ticket_id"]) == ["Z", "A", "M"]
    assert list(out["priority"]) == ["Medium", None, "Critical"]


# -------------------------------------------------------------- evaluation files
def test_priority_labels_file():
    labels = pd.read_csv(config.EVAL_DIR / "priority_labels.csv", dtype=str)
    tickets = pd.read_csv(config.EVAL_DIR / "handwritten_eval_set.csv", dtype=str)
    assert set(labels["ticket_id"]) == set(tickets["ticket_id"])
    assert set(labels["priority"]) <= set(LEVELS)


def test_evaluation_script_runs():
    res = subprocess.run([sys.executable, "scripts/evaluate_priority.py"],
                         cwd=config.PROJECT_ROOT, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stdout + res.stderr
    report = json.loads((config.ARTIFACTS_DIR / "priority_eval.json").read_text("utf-8"))
    e = report["evaluation"]
    assert e["n"] == 48 and 0 <= e["exact_agreement"] <= e["within_one_level"] <= 1
    assert sum(report["demo_data_distribution"].values()) == 3000


def test_score_frame_reasons_match_single_scoring():
    from supportiq.priority.rules import reasons_text
    msgs = ["I was charged twice, please help ASAP", "hello", "Someone hacked my account"]
    out = score_frame(pd.DataFrame({"ticket_id": ["a", "b", "c"], "message": msgs}))
    assert list(out["priority_reasons"]) == [reasons_text(score_priority(m)) for m in msgs]
    assert out.loc[1, "priority_reasons"] == "" and "security" in out.loc[2, "priority_reasons"]
