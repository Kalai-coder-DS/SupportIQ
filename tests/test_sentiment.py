"""Sentiment tests.

Part 1 uses a small stand-in analyzer to test SupportIQ's own logic (thresholds, driver
words, negation, domain words, fallback). Part 2 runs only where the real vaderSentiment
package is installed.
"""
import math
import subprocess
import sys
import types

import pandas as pd
import pytest

from supportiq import config
from supportiq.sentiment import vader


class FakeAnalyzer:
    """Minimal VADER-like analyzer: sums word scores, flips after a negation."""

    def __init__(self):
        self.lexicon = {"good": 1.9, "great": 3.1, "bad": -2.5, "thanks": 1.9,
                        "angry": -2.3, "delayed": -9.9}

    def polarity_scores(self, text):
        words = [w.strip("'") for w in vader._WORD_RE.findall(text.lower())]
        total = 0.0
        for i, w in enumerate(words):
            if w in self.lexicon:
                v = self.lexicon[w]
                if any(p.replace("'", "") in vader.FALLBACK_NEGATIONS
                       for p in words[max(0, i - 3):i]):
                    v = -v
                total += v
        compound = total / math.sqrt(total * total + 15)
        pos = max(compound, 0.0)
        neg = max(-compound, 0.0)
        return {"compound": compound, "pos": pos, "neg": neg, "neu": 1 - pos - neg}


@pytest.fixture
def fake():
    return FakeAnalyzer()


# ------------------------------------------------------------------- own logic
@pytest.mark.parametrize("score,label", [(0.05, "Positive"), (0.9, "Positive"),
                                         (0.049, "Neutral"), (0.0, "Neutral"),
                                         (-0.049, "Neutral"), (-0.05, "Negative"),
                                         (-1.0, "Negative")])
def test_label_thresholds(score, label):
    assert vader.label_for(score) == label


@pytest.mark.parametrize("text", [None, "", "   ", "!!!", "🙂"])
def test_empty_or_wordless_text(text, fake):
    r = vader.analyse(text, fake)
    assert r.is_empty and r.label is None and r.compound is None


def test_basic_labels(fake):
    assert vader.analyse("great service, thanks", fake).label == "Positive"
    assert vader.analyse("bad experience, very angry", fake).label == "Negative"
    assert vader.analyse("how do I change my email", fake).label == "Neutral"


def test_drivers_listed_strongest_first(fake):
    r = vader.analyse("good but bad", fake)
    assert [w for w, _, _ in r.drivers] == ["bad", "good"]


def test_negation_detected_in_drivers(fake):
    r = vader.analyse("this is not good", fake)
    assert r.drivers == [("good", 1.9, True)]
    assert r.label == "Negative"


@pytest.mark.parametrize("neg", ["not", "never", "didn't", "dont", "isn't"])
def test_negation_forms(fake, neg):
    r = vader.analyse(f"it was {neg} good", fake)
    assert r.drivers[0][2] is True


def test_negation_window_is_three_words(fake):
    r = vader.analyse("not that it was all very good", fake)
    assert r.drivers[0][2] is False


def test_original_text_is_used_not_cleaned(fake):
    # emoji/punctuation must reach the analyzer; cleaning would remove them
    seen = {}

    class Spy(FakeAnalyzer):
        def polarity_scores(self, text):
            seen["text"] = text
            return super().polarity_scores(text)

    vader.analyse("Great!!! 😊", Spy())
    assert seen["text"] == "Great!!! 😊"


def test_analyse_frame_alignment(fake):
    df = pd.DataFrame({"ticket_id": ["Z", "A", "M"], "message": ["great thanks", "", "bad"]})
    out = vader.analyse_frame(df, analyzer=fake)
    assert list(out["ticket_id"]) == ["Z", "A", "M"]
    assert list(out["sentiment"]) == ["Positive", None, "Negative"]


def test_domain_words_never_override_existing_scores(monkeypatch):
    class StubSIA(FakeAnalyzer):
        pass

    module = types.ModuleType("vaderSentiment.vaderSentiment")
    module.SentimentIntensityAnalyzer = StubSIA
    module.NEGATE = ["not", "don't"]
    package = types.ModuleType("vaderSentiment")
    package.vaderSentiment = module
    monkeypatch.setitem(sys.modules, "vaderSentiment", package)
    monkeypatch.setitem(sys.modules, "vaderSentiment.vaderSentiment", module)
    monkeypatch.setattr(vader, "_analyzers", {})

    with_domain = vader.get_analyzer(True)
    plain = vader.get_analyzer(False)
    assert with_domain.lexicon["delayed"] == -9.9           # existing score kept
    assert with_domain.lexicon["crashes"] == vader.DOMAIN_LEXICON["crashes"]  # missing word added
    assert "crashes" not in plain.lexicon
    assert vader.get_analyzer(True) is with_domain           # cached
    r = vader.analyse("the app crashes", with_domain)
    assert r.domain_words_used == ["crashes"] and r.label == "Negative"


def test_missing_package_gives_clear_error(monkeypatch):
    monkeypatch.setattr(vader, "_analyzers", {})
    monkeypatch.setitem(sys.modules, "vaderSentiment", None)
    monkeypatch.setitem(sys.modules, "vaderSentiment.vaderSentiment", None)
    with pytest.raises(vader.SentimentUnavailableError, match="pip install"):
        vader.get_analyzer()


def test_labels_file_matches_eval_set():
    tickets = pd.read_csv(config.EVAL_DIR / "handwritten_eval_set.csv", dtype=str)
    labels = pd.read_csv(config.EVAL_DIR / "sentiment_labels.csv", dtype=str)
    assert set(labels["ticket_id"]) == set(tickets["ticket_id"])
    assert set(labels["sentiment"]) <= {"negative", "neutral", "positive"}
    assert labels["ticket_id"].is_unique


# --------------------------------------------------------- real VADER (laptop)
class TestRealVader:
    @pytest.fixture(autouse=True)
    def _needs_vader(self, monkeypatch):
        pytest.importorskip("vaderSentiment")
        monkeypatch.setattr(vader, "_analyzers", {})

    @pytest.mark.parametrize("text,label", [
        ("Thank you so much, the team was really helpful!", "Positive"),
        ("This is terrible service and I am very angry.", "Negative"),
        ("How do I change the email address on my account?", "Neutral"),
        ("The app is not working on my phone", "Negative"),   # needs the 'working' addition
        ("The app crashes every time I open it", "Negative"),  # needs the 'crashes' addition
    ])
    def test_examples(self, text, label):
        assert vader.analyse(text).label == label

    def test_domain_words_do_not_change_vader_scores(self):
        base = vader.get_analyzer(False).lexicon
        ours = vader.get_analyzer(True).lexicon
        for word, score in vader.DOMAIN_LEXICON.items():
            assert ours[word] == base.get(word, score)

    def test_exclamation_and_caps_strengthen_tone(self):
        calm = vader.analyse("This is bad").compound
        loud = vader.analyse("This is BAD!!!").compound
        assert loud < calm < 0

    def test_evaluation_script_runs(self):
        result = subprocess.run([sys.executable, "scripts/evaluate_sentiment.py"],
                                cwd=config.PROJECT_ROOT, capture_output=True, text=True,
                                timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        import json
        report = json.loads((config.ARTIFACTS_DIR / "sentiment_eval.json").read_text("utf-8"))
        assert report["with_domain_words"]["n"] == 48
        assert 0 <= report["with_domain_words"]["agreement"] <= 1
