"""Loading the trained category model and making explained predictions.

If the model file is missing, corrupt or incompatible, a ModelUnavailableError with a
plain-English message is raised; the app shows it instead of crashing.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

from supportiq.models.train import METRICS_PATH, MODEL_PATH, UNCERTAIN_THRESHOLD
from supportiq.nlp.preprocessing import clean_text

RETRAIN_HINT = "Run 'python scripts/train_model.py' to create it."


class ModelUnavailableError(Exception):
    pass


@dataclass
class CategoryPrediction:
    label: str | None
    confidence: float | None
    probabilities: list[tuple[str, float]] = field(default_factory=list)  # highest first
    is_uncertain: bool = False
    is_empty: bool = False
    top_terms: list[tuple[str, float]] = field(default_factory=list)


@dataclass
class LoadedModel:
    pipeline: object
    summary: dict
    warnings: list[str]


_cache: dict[tuple[str, float], LoadedModel] = {}


def load_model(path: Path | str = MODEL_PATH) -> LoadedModel:
    """Load (and cache) the model. Re-reads the file automatically after retraining."""
    path = Path(path)
    if not path.exists():
        raise ModelUnavailableError(f"No trained category model was found. {RETRAIN_HINT}")
    key = (str(path), path.stat().st_mtime)
    if key in _cache:
        return _cache[key]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            bundle = joblib.load(path)
        except Exception as exc:  # corrupt file, wrong format, missing module…
            raise ModelUnavailableError(
                f"The model file could not be loaded ({type(exc).__name__}). {RETRAIN_HINT}"
            ) from exc
    if not isinstance(bundle, dict) or "model" not in bundle \
            or not hasattr(bundle["model"], "predict_proba"):
        raise ModelUnavailableError(f"The model file is not a SupportIQ category model. "
                                    f"{RETRAIN_HINT}")
    notes = [str(w.message) for w in caught if "version" in str(w.message).lower()]
    if notes:
        notes = ["The model was saved with a different scikit-learn version. Retrain it "
                 "('python scripts/train_model.py') to be safe."]
    loaded = LoadedModel(bundle["model"], bundle.get("metrics_summary", {}), notes)
    _cache.clear()
    _cache[key] = loaded
    return loaded


def load_metrics(path: Path | str = METRICS_PATH) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ explanation
def _class_weights(clf) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-class weights for each feature, for linear models and Naive Bayes."""
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_), clf.classes_
    if isinstance(clf, CalibratedClassifierCV):
        coefs = [c.estimator.coef_ for c in clf.calibrated_classifiers_
                 if hasattr(c.estimator, "coef_")]
        if coefs:
            return np.mean(coefs, axis=0), clf.classes_
    if hasattr(clf, "feature_log_prob_"):
        logp = np.asarray(clf.feature_log_prob_)
        return logp - logp.mean(axis=0), clf.classes_
    return None


def top_terms(pipeline, text: str, label: str, k: int = 6) -> list[tuple[str, float]]:
    """Words/phrases in THIS message that pushed the model most towards ``label``."""
    try:
        clean = pipeline.named_steps["clean"]
        features = pipeline.named_steps["features"]
        weights = _class_weights(pipeline.named_steps["clf"])
        if weights is None:
            return []
        coef, classes = weights
        if coef.shape[0] == 1 or label not in list(classes):
            return []
        row = coef[list(classes).index(label)]
        x = features.transform(clean.transform([text])).tocsr()
        names = features.get_feature_names_out()
        contrib = {}
        for j, v in zip(x.indices, x.data):
            score = v * row[j]
            if score <= 0:
                continue
            name = names[j].split("__", 1)[-1]   # drop "words__" prefix from feature unions
            if names[j].startswith("chars__"):
                continue                          # character fragments are not readable
            contrib[name] = contrib.get(name, 0.0) + float(score)
        ranked = sorted(contrib.items(), key=lambda kv: -kv[1])
        return [(t, round(s, 3)) for t, s in ranked[:k]]
    except Exception:  # explanations are a bonus; never break the prediction
        return []


# -------------------------------------------------------------------- predicting
def predict(text: str | None, model: LoadedModel | None = None) -> CategoryPrediction:
    if not clean_text(text):
        return CategoryPrediction(label=None, confidence=None, is_empty=True)
    model = model or load_model()
    pipe = model.pipeline
    try:
        proba = pipe.predict_proba([text])[0]
    except Exception as exc:  # corrupted or incompatible model object
        raise ModelUnavailableError(f"The model could not make a prediction "
                                    f"({type(exc).__name__}). {RETRAIN_HINT}") from exc
    classes = list(pipe.classes_)
    order = np.argsort(proba)[::-1]
    probs = [(classes[i], float(proba[i])) for i in order]
    label, conf = probs[0]
    return CategoryPrediction(label=label, confidence=conf, probabilities=probs,
                              is_uncertain=conf < UNCERTAIN_THRESHOLD,
                              top_terms=top_terms(pipe, text, label))


def predict_frame(df: pd.DataFrame, text_col: str = "message", id_col: str = "ticket_id",
                  model: LoadedModel | None = None) -> pd.DataFrame:
    """Predict for many tickets. Output rows are keyed by ticket ID, in the input order."""
    model = model or load_model()
    out = pd.DataFrame({id_col: df[id_col].values,
                        "predicted_category": None, "confidence": np.nan,
                        "is_uncertain": False}).astype({"predicted_category": object})
    pipe = model.pipeline
    has_clean_step = hasattr(pipe, "named_steps") and "clean" in pipe.named_steps
    if has_clean_step:  # clean once, then run the rest of the pipeline on the cleaned text
        cleaned = pipe.named_steps["clean"].transform(df[text_col].tolist())
        rest = pipe[1:]
    else:
        cleaned = [clean_text(t) for t in df[text_col].tolist()]
        rest = pipe
    usable = [i for i, t in enumerate(cleaned) if t]
    if usable:
        try:
            batch = [cleaned[i] for i in usable] if has_clean_step \
                else [df[text_col].iloc[i] for i in usable]
            proba = rest.predict_proba(batch)
        except Exception as exc:
            raise ModelUnavailableError(f"The model could not make predictions "
                                        f"({type(exc).__name__}). {RETRAIN_HINT}") from exc
        classes = np.asarray(pipe.classes_)
        best = proba.argmax(axis=1)
        out.loc[usable, "predicted_category"] = classes[best]
        out.loc[usable, "confidence"] = proba.max(axis=1)
        out.loc[usable, "is_uncertain"] = proba.max(axis=1) < UNCERTAIN_THRESHOLD
    return out
