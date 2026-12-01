"""Train, compare and evaluate ticket-category models.

Evaluation protocol (no shortcuts):
1. Messages are cleaned, then de-duplicated on their cleaned text BEFORE splitting, so the
   same (or near-identical) message can never be in both training and test data.
2. Stratified 80/20 split with a fixed seed. The 20% test set is touched exactly once.
3. Candidate models are compared with 5-fold stratified cross-validation on the training
   part only, using macro-averaged F1 (treats every category equally, so small categories
   count as much as large ones).
4. The best candidate is refitted on all training data and evaluated once on the test set.
5. As a reality check it is also evaluated on a separate hand-written set that was never
   used for training or model selection.
Only the message text is used as input; subject and department are excluded (leakage).
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from supportiq import config
from supportiq.data.schema import CATEGORIES
from supportiq.nlp.preprocessing import clean_text

MODEL_PATH = config.ARTIFACTS_DIR / "category_model.joblib"
METRICS_PATH = config.ARTIFACTS_DIR / "category_metrics.json"
MODEL_CARD_PATH = config.ARTIFACTS_DIR / "model_card.md"
EVAL_SET_PATH = config.EVAL_DIR / "handwritten_eval_set.csv"
UNCERTAIN_THRESHOLD = 0.50  # top probability below this -> "uncertain, please review"


def clean_texts(texts) -> list[str]:
    """Pipeline step: apply the Phase 4 preprocessing to every message."""
    return [clean_text(t) for t in texts]


def _word_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def _char_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)


def _pipe(features, clf) -> Pipeline:
    return Pipeline([("clean", FunctionTransformer(clean_texts)), ("features", features),
                     ("clf", clf)])


def candidate_models(seed: int = config.RANDOM_SEED) -> dict[str, Pipeline]:
    words_chars = lambda: FeatureUnion([("words", _word_tfidf()), ("chars", _char_tfidf())])  # noqa: E731
    return {
        "Baseline: always predict the most common category":
            _pipe(_word_tfidf(), DummyClassifier(strategy="most_frequent")),
        "TF-IDF words + Naive Bayes": _pipe(_word_tfidf(), ComplementNB()),
        "TF-IDF words + Logistic Regression":
            _pipe(_word_tfidf(), LogisticRegression(max_iter=2000, C=4.0,
                                                    class_weight="balanced")),
        "TF-IDF words + Linear SVM":
            _pipe(_word_tfidf(), LinearSVC(C=0.5, class_weight="balanced", random_state=seed)),
        "TF-IDF words+characters + Logistic Regression":
            _pipe(words_chars(), LogisticRegression(max_iter=2000, C=4.0,
                                                    class_weight="balanced")),
        "TF-IDF words+characters + Linear SVM":
            _pipe(words_chars(), LinearSVC(C=0.5, class_weight="balanced", random_state=seed)),
    }


def with_probabilities(pipe: Pipeline) -> Pipeline:
    """Linear SVMs give scores, not probabilities. Calibrate them so confidence means something."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return pipe
    calibrated = CalibratedClassifierCV(clf, cv=5, method="sigmoid")
    return Pipeline(pipe.steps[:-1] + [("clf", calibrated)])


# ------------------------------------------------------------------------- data
@dataclass
class PreparedData:
    X_train: pd.Series
    X_test: pd.Series
    y_train: pd.Series
    y_test: pd.Series
    n_raw: int
    n_duplicates_removed: int
    data_sha256: str


def prepare_data(df: pd.DataFrame, test_size: float = 0.2,
                 seed: int = config.RANDOM_SEED) -> PreparedData:
    df = df[df["category"].isin(CATEGORIES) & df["message"].notna()].copy()
    df["_key"] = clean_texts(df["message"])
    df = df[df["_key"].str.len() > 0]
    n_raw = len(df)
    df = df.drop_duplicates("_key", keep="first")
    digest = hashlib.sha256("\n".join(df["message"]).encode("utf-8")).hexdigest()
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["category"], test_size=test_size, stratify=df["category"],
        random_state=seed)
    return PreparedData(X_train, X_test, y_train, y_test, n_raw, n_raw - len(df), digest)


# ------------------------------------------------------------------- evaluation
def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    labels = [c for c in CATEGORIES if c in set(y) | set(pred)]
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "per_class": {lab: {"precision": float(p[i]), "recall": float(r[i]),
                            "f1": float(f[i]), "support": int(s[i])}
                      for i, lab in enumerate(labels)},
        "labels": labels,
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "report_text": classification_report(y, pred, labels=labels, zero_division=0),
    }
    if hasattr(model, "predict_proba"):
        top = model.predict_proba(X).max(axis=1)
        confident = top >= UNCERTAIN_THRESHOLD
        correct = np.asarray(pred) == np.asarray(y)
        out["confidence"] = {
            "threshold": UNCERTAIN_THRESHOLD,
            "share_flagged_uncertain": float(1 - confident.mean()),
            "accuracy_when_confident": float(correct[confident].mean()) if confident.any() else None,
            "accuracy_when_uncertain": float(correct[~confident].mean()) if (~confident).any() else None,
            "mean_top_probability": float(top.mean()),
        }
    return out


def compare_candidates(data: PreparedData, folds: int = 5,
                       seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name, model in candidate_models(seed).items():
        t0 = time.perf_counter()
        res = cross_validate(model, data.X_train, data.y_train, cv=cv,
                             scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"})
        rows.append({"model": name,
                     "cv_macro_f1_mean": float(res["test_macro_f1"].mean()),
                     "cv_macro_f1_std": float(res["test_macro_f1"].std()),
                     "cv_accuracy_mean": float(res["test_accuracy"].mean()),
                     "seconds": round(time.perf_counter() - t0, 2)})
    return pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False,
                                          kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------------ train
def train_and_evaluate(df: pd.DataFrame, eval_df: pd.DataFrame | None = None,
                       seed: int = config.RANDOM_SEED, folds: int = 5) -> tuple[Pipeline, dict]:
    t_start = time.perf_counter()
    data = prepare_data(df, seed=seed)
    comparison = compare_candidates(data, folds=folds, seed=seed)
    real = comparison[~comparison["model"].str.startswith("Baseline")]
    best_name = real.iloc[0]["model"]

    model = with_probabilities(candidate_models(seed)[best_name])
    t0 = time.perf_counter()
    model.fit(data.X_train, data.y_train)
    fit_seconds = time.perf_counter() - t0

    metrics = {
        "model_name": best_name,
        "selection": "Highest mean macro-F1 in 5-fold cross-validation on the training data.",
        "trained_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "data": {"source": "SupportIQ synthetic dataset (data/sample/sample_tickets.csv)",
                 "rows_usable": data.n_raw, "duplicates_removed_before_split": data.n_duplicates_removed,
                 "train_rows": int(len(data.X_train)), "test_rows": int(len(data.X_test)),
                 "sha256": data.data_sha256, "input": "message text only",
                 "train_class_counts": data.y_train.value_counts().to_dict()},
        "train_test_overlap": int(len(set(clean_texts(data.X_train)) & set(clean_texts(data.X_test)))),
        "cv_comparison": comparison.to_dict("records"),
        "test": evaluate(model, data.X_test, data.y_test),
        "fit_seconds": round(fit_seconds, 2),
    }
    if eval_df is not None and len(eval_df):
        ev = eval_df[eval_df["category"].isin(CATEGORIES)]
        metrics["handwritten_check"] = evaluate(model, ev["message"], ev["category"])
        metrics["handwritten_check"]["source"] = str(EVAL_SET_PATH.relative_to(config.PROJECT_ROOT))
    metrics["total_seconds"] = round(time.perf_counter() - t_start, 2)
    return model, metrics


def save(model: Pipeline, metrics: dict, model_path: Path = MODEL_PATH,
         metrics_path: Path = METRICS_PATH, card_path: Path = MODEL_CARD_PATH) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metrics_summary": {
        "model_name": metrics["model_name"], "trained_at": metrics["trained_at"],
        "scikit_learn": metrics["environment"]["scikit_learn"],
        "test_macro_f1": metrics["test"]["macro_f1"]}}, model_path)
    metrics["model_file_kb"] = round(model_path.stat().st_size / 1024, 1)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    card_path.write_text(model_card(metrics), encoding="utf-8")


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def model_card(m: dict) -> str:
    t, h = m["test"], m.get("handwritten_check")
    lines = [
        "# Model Card — Ticket Category Classifier", "",
        f"_Generated by `scripts/train_model.py` on {m['trained_at']}. Every number below was "
        "measured, not typed in._", "",
        "## What it does",
        "Predicts one of 8 issue categories from the customer's message text. It is a "
        "**machine-learning model** trained on labelled examples.", "",
        "## Model", f"- Chosen model: **{m['model_name']}**", f"- Selection: {m['selection']}",
        f"- Environment: Python {m['environment']['python']}, scikit-learn "
        f"{m['environment']['scikit_learn']}",
        f"- Training time (final fit): {m['fit_seconds']} s · model file: "
        f"{m.get('model_file_kb', '?')} KB", "",
        "## Data",
        f"- {m['data']['source']} — **synthetic**, generated by a program.",
        f"- {m['data']['rows_usable']:,} usable rows; {m['data']['duplicates_removed_before_split']:,} "
        "duplicates (same text after cleaning) removed **before** splitting.",
        f"- Train {m['data']['train_rows']:,} / test {m['data']['test_rows']:,} (stratified, seed 42). "
        f"Overlapping cleaned texts between train and test: {m['train_test_overlap']}.",
        "- Input: message text only (subject and department excluded to avoid leakage).", "",
        "## Model comparison (5-fold cross-validation on training data)", "",
        "| Model | Macro-F1 (mean ± sd) | Accuracy | Time (s) |", "|---|---|---|---|"]
    for r in m["cv_comparison"]:
        lines.append(f"| {r['model']} | {r['cv_macro_f1_mean']:.3f} ± {r['cv_macro_f1_std']:.3f} "
                     f"| {r['cv_accuracy_mean']:.3f} | {r['seconds']} |")
    lines += ["", "## Results", "", "| Evaluation | Rows | Accuracy | Macro-F1 |", "|---|---|---|---|",
              f"| Held-out test set (synthetic) | {t['n']} | {_pct(t['accuracy'])} | {_pct(t['macro_f1'])} |"]
    if h:
        lines.append(f"| Hand-written realistic tickets | {h['n']} | {_pct(h['accuracy'])} | "
                     f"{_pct(h['macro_f1'])} |")
    lines += ["", "### Per-category results (test set)", "",
              "| Category | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for lab, v in t["per_class"].items():
        lines.append(f"| {lab} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} | {v['support']} |")
    if h:
        lines += ["", "### Per-category results (hand-written tickets)", "",
                  "| Category | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
        for lab, v in h["per_class"].items():
            lines.append(f"| {lab} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} | {v['support']} |")
    if "confidence" in t:
        c = t["confidence"]
        lines += ["", "## Confidence",
                  f"Predictions with a top probability below {c['threshold']:.0%} are shown as "
                  "**uncertain — please review**.",
                  f"- Test set: {_pct(c['share_flagged_uncertain'])} flagged; accuracy when "
                  f"confident {_pct(c['accuracy_when_confident'])}."]
        if h and "confidence" in h:
            hc = h["confidence"]
            lines.append(f"- Hand-written: {_pct(hc['share_flagged_uncertain'])} flagged; accuracy "
                         f"when confident {_pct(hc['accuracy_when_confident'])}, when uncertain "
                         f"{_pct(hc['accuracy_when_uncertain'])}.")
    lines += ["", "## Limitations",
              "- Trained on synthetic text that is far more regular than real tickets, so the test-set "
              "score is optimistic. The hand-written result is the better guide, but it has only "
              f"{h['n'] if h else 0} tickets, so it is a rough estimate.",
              "- One label per ticket: messages about two problems get only the main one.",
              "- English only. Categories outside the 8 trained ones fall into the nearest category or "
              "are flagged as uncertain.",
              "- Retrain on real labelled tickets before relying on it in practice.", ""]
    return "\n".join(lines)
