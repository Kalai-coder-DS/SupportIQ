import joblib
import numpy as np
import pandas as pd
import pytest

from supportiq import config
from supportiq.data.schema import CATEGORIES
from supportiq.models import classifier, train
from supportiq.models.classifier import ModelUnavailableError


@pytest.fixture(scope="module")
def sample_df():
    return pd.read_csv(config.SAMPLE_TICKETS_CSV, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def eval_df():
    return pd.read_csv(train.EVAL_SET_PATH, dtype=str, keep_default_na=False)


@pytest.fixture(scope="module")
def trained(sample_df, eval_df, tmp_path_factory):
    model, metrics = train.train_and_evaluate(sample_df, eval_df, folds=3)
    d = tmp_path_factory.mktemp("artifacts")
    paths = dict(model_path=d / "m.joblib", metrics_path=d / "m.json", card_path=d / "card.md")
    train.save(model, metrics, **paths)
    return model, metrics, paths


# ------------------------------------------------------------------ data handling
def test_no_overlap_between_train_and_test(sample_df):
    data = train.prepare_data(sample_df)
    tr, te = set(train.clean_texts(data.X_train)), set(train.clean_texts(data.X_test))
    assert not tr & te
    assert data.n_duplicates_removed > 0  # the synthetic data does contain duplicates


def test_split_is_stratified_and_reproducible(sample_df):
    a, b = train.prepare_data(sample_df), train.prepare_data(sample_df)
    assert list(a.X_test.index) == list(b.X_test.index)
    share_train = a.y_train.value_counts(normalize=True)
    share_test = a.y_test.value_counts(normalize=True)
    assert (share_train - share_test).abs().max() < 0.02
    assert set(a.y_test) == set(CATEGORIES)


def test_only_known_categories_and_nonempty_text_used():
    rows = []
    for i in range(10):
        rows += [(f"charged twice order {i}", "Payment and Billing"),
                 ("", "Other"),
                 (f"parcel late again {i}", "Not a category"),
                 (f"general question number {i}", "Other")]
    df = pd.DataFrame(rows, columns=["message", "category"])
    data = train.prepare_data(df, test_size=0.5)
    used = pd.concat([data.y_train, data.y_test])
    assert set(used) == {"Payment and Billing", "Other"}
    assert len(used) == 20  # 10 empty messages and 10 unknown-category rows left out


# ---------------------------------------------------------------- training result
def test_metrics_are_complete_and_consistent(trained):
    _, m, _ = trained
    t = m["test"]
    assert t["n"] == m["data"]["test_rows"]
    assert sum(v["support"] for v in t["per_class"].values()) == t["n"]
    assert np.asarray(t["confusion_matrix"]).sum() == t["n"]
    assert 0 <= t["macro_f1"] <= 1 and 0 <= t["accuracy"] <= 1
    assert m["train_test_overlap"] == 0
    assert "handwritten_check" in m and m["handwritten_check"]["n"] == 48


def test_chosen_model_beats_baseline_and_is_not_baseline(trained):
    _, m, _ = trained
    assert not m["model_name"].startswith("Baseline")
    scores = {r["model"]: r["cv_macro_f1_mean"] for r in m["cv_comparison"]}
    baseline = next(v for k, v in scores.items() if k.startswith("Baseline"))
    assert scores[m["model_name"]] > baseline + 0.5


def test_model_outputs_probabilities(trained):
    model, _, _ = trained
    p = model.predict_proba(["I was charged twice"])
    assert p.shape == (1, len(CATEGORIES)) and abs(p.sum() - 1) < 1e-6


def test_saved_files_and_model_card(trained):
    _, m, paths = trained
    assert paths["model_path"].exists() and paths["metrics_path"].exists()
    card = paths["card_path"].read_text(encoding="utf-8")
    assert f"{m['test']['accuracy']:.1%}" in card          # numbers come from metrics
    assert "synthetic" in card and "Limitations" in card


def test_saved_model_reloads_with_same_predictions(trained, sample_df):
    model, _, paths = trained
    loaded = classifier.load_model(paths["model_path"])
    texts = sample_df["message"].head(50).tolist()
    assert list(loaded.pipeline.predict(texts)) == list(model.predict(texts))


# ------------------------------------------------------------------ loading safety
def test_missing_model_file(tmp_path):
    with pytest.raises(ModelUnavailableError, match="train_model.py"):
        classifier.load_model(tmp_path / "nope.joblib")


def test_corrupt_model_file(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"this is not a model")
    with pytest.raises(ModelUnavailableError):
        classifier.load_model(bad)


def test_wrong_object_in_model_file(tmp_path):
    wrong = tmp_path / "wrong.joblib"
    joblib.dump({"model": "hello"}, wrong)
    with pytest.raises(ModelUnavailableError):
        classifier.load_model(wrong)


def test_missing_metrics_returns_none(tmp_path):
    assert classifier.load_metrics(tmp_path / "none.json") is None


# ----------------------------------------------------------------------- predicting
@pytest.fixture(scope="module")
def loaded(trained):
    return classifier.load_model(trained[2]["model_path"])


def test_predict_returns_sorted_probabilities(loaded):
    p = classifier.predict("I was charged twice for order #482193", loaded)
    probs = [x for _, x in p.probabilities]
    assert probs == sorted(probs, reverse=True) and abs(sum(probs) - 1) < 1e-6
    assert p.label == p.probabilities[0][0] and p.confidence == probs[0]
    assert p.label in CATEGORIES


@pytest.mark.parametrize("text", ["", "   ", None, "!!!", "the and is"])
def test_predict_empty_text(loaded, text):
    p = classifier.predict(text, loaded)
    assert p.is_empty and p.label is None and p.confidence is None


def test_uncertain_flag_matches_threshold(loaded, eval_df):
    for msg in eval_df["message"]:
        p = classifier.predict(msg, loaded)
        assert p.is_uncertain == (p.confidence < train.UNCERTAIN_THRESHOLD)


def test_explanation_terms_come_from_the_message(loaded):
    msg = "My refund for the returned shoes has not reached my bank account"
    p = classifier.predict(msg, loaded)
    cleaned = classifier.clean_text(msg)
    assert p.top_terms, "expected at least one explaining term"
    for term, weight in p.top_terms:
        assert weight > 0 and all(word in cleaned.split() for word in term.split())


def test_predict_frame_keeps_ticket_alignment(loaded):
    df = pd.DataFrame({"ticket_id": ["Z9", "A1", "M5", "B2"],
                       "message": ["I was charged twice", "", "my parcel never arrived",
                                   "app crashes on login"]})
    out = classifier.predict_frame(df, model=loaded)
    assert list(out["ticket_id"]) == ["Z9", "A1", "M5", "B2"]
    assert out.loc[1, "predicted_category"] is None and np.isnan(out.loc[1, "confidence"])
    single = classifier.predict("my parcel never arrived", loaded)
    assert out.loc[2, "predicted_category"] == single.label
    assert out.loc[2, "confidence"] == pytest.approx(single.confidence)


def test_very_long_and_unusual_text(loaded):
    p = classifier.predict("Order not delivered 😡 " * 2000, loaded)
    assert p.label in CATEGORIES
    p2 = classifier.predict("मेरा ऑर्डर नहीं आया", loaded)  # no English words left
    assert p2.is_empty


# ------------------------------------------------------------- shipped artifacts
def test_shipped_model_and_metrics_exist_and_agree():
    m = classifier.load_metrics()
    loaded = classifier.load_model()
    assert m is not None and loaded.summary["model_name"] == m["model_name"]
    assert loaded.summary["test_macro_f1"] == pytest.approx(m["test"]["macro_f1"])


# ------------------------------------------------- prediction failures (Phase 11)
class _BrokenPipeline:
    classes_ = ["Other"]

    def predict_proba(self, X):
        raise ValueError("corrupted model")


def test_prediction_failure_becomes_friendly_error():
    broken = classifier.LoadedModel(_BrokenPipeline(), {}, [])
    with pytest.raises(ModelUnavailableError, match="could not make a prediction"):
        classifier.predict("I was charged twice", broken)
    df = pd.DataFrame({"ticket_id": ["a"], "message": ["I was charged twice"]})
    with pytest.raises(ModelUnavailableError, match="could not make predictions"):
        classifier.predict_frame(df, model=broken)
