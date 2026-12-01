"""Serialisable inference bundle: cleaning + features + model + decision bias.

This is the only object the dashboard and the hidden-test scorer need:

    bundle = NIDSBundle.load("models/best.joblib")
    labels, proba = bundle.predict(raw_dataframe)
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import BENIGN, LABEL_COL
from .preprocess import clean_frame


class NIDSBundle:
    def __init__(self, pipeline, model, classes: list[str], log_bias=None, meta: dict | None = None):
        self.pipeline = pipeline
        self.model = model
        self.classes = list(classes)
        self.log_bias = np.zeros(len(classes)) if log_bias is None else np.asarray(log_bias)
        self.meta = meta or {}

    # ---------------------------------------------------------------- core
    def features(self, df: pd.DataFrame) -> np.ndarray:
        """Raw or already-cleaned frame -> model input matrix."""
        clean = clean_frame(df, self.pipeline.input_cols_)
        return self.pipeline.transform(clean.drop(columns=[LABEL_COL], errors="ignore"))

    def proba_from_matrix(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def decide(self, proba: np.ndarray) -> np.ndarray:
        """Bias-adjusted argmax (biases tuned on validation for macro-F1)."""
        scores = np.log(np.clip(proba, 1e-12, 1.0)) + self.log_bias
        return scores.argmax(axis=1)

    def predict(self, df: pd.DataFrame, batch: int = 200_000):
        """Returns (label strings, probability matrix) for a raw CICFlowMeter frame."""
        probas = []
        for i in range(0, len(df), batch):
            probas.append(self.proba_from_matrix(self.features(df.iloc[i:i + batch])))
        proba = np.vstack(probas) if probas else np.zeros((0, len(self.classes)))
        labels = np.asarray(self.classes, dtype=object)[self.decide(proba)]
        return labels, proba

    def threat_score(self, proba: np.ndarray) -> np.ndarray:
        """P(malicious) = 1 - P(Benign)."""
        return 1.0 - proba[:, self.classes.index(BENIGN)]

    # ------------------------------------------------------------- persist
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        joblib.dump(self, tmp, compress=3)
        tmp.replace(path)  # atomic

    @staticmethod
    def load(path: str | Path) -> "NIDSBundle":
        return joblib.load(path)
