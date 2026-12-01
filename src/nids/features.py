"""Phase 1c — feature preprocessing and selection.

``FeaturePipeline`` is fitted on the training split only and serialised with the
model, so inference (dashboard / hidden test) applies the identical transform.

Selection strategy (three stages, all fitted on train only):
  1. drop constant / near-constant features (zero information),
  2. drop redundant features (|Spearman rho| > ``corr_threshold``; keep the first
     in canonical order) - CICFlowMeter emits many exact aliases, e.g.
     ``Subflow Fwd Pkts == Tot Fwd Pkts`` and ``Fwd Seg Size Avg == Fwd Pkt Len Mean``,
  3. optional top-k by model importance (set via ``keep``).

Missing values: rate features are NaN/inf when ``Flow Duration == 0``; they are
imputed with the sentinel ``-1`` (outside every feature's valid range, and the same
convention CICFlowMeter uses for ``Init Fwd/Bwd Win Byts``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MISSING_SENTINEL = -1.0


class FeaturePipeline:
    def __init__(self, corr_threshold: float = 0.99, corr_sample: int = 200_000,
                 random_state: int = 42):
        self.corr_threshold = corr_threshold
        self.corr_sample = corr_sample
        self.random_state = random_state
        self.input_cols_: list[str] = []
        self.dropped_: dict[str, str] = {}
        self.selected_: list[str] = []
        # scaling for neural models
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame) -> "FeaturePipeline":
        self.input_cols_ = list(X.columns)
        Xs = X.sample(n=min(self.corr_sample, len(X)), random_state=self.random_state)
        Xs = Xs.fillna(MISSING_SENTINEL)

        keep = []
        for c in self.input_cols_:
            if Xs[c].nunique() <= 1 and X[c].nunique(dropna=False) <= 1:
                self.dropped_[c] = "constant"
            else:
                keep.append(c)

        # rank-based correlation is robust to the heavy tails of flow statistics
        corr = Xs[keep].rank().corr().abs().fillna(0).to_numpy(copy=True)
        np.fill_diagonal(corr, 0)
        removed = set()
        for i, c in enumerate(keep):
            if c in removed:
                continue
            for j in range(i + 1, len(keep)):
                if keep[j] not in removed and corr[i, j] > self.corr_threshold:
                    removed.add(keep[j])
                    self.dropped_[keep[j]] = f"redundant with '{c}' (rho={corr[i, j]:.3f})"
        self.selected_ = [c for c in keep if c not in removed]
        self._fit_scaler(X)
        return self

    def keep_only(self, cols: list[str], X: pd.DataFrame | None = None) -> "FeaturePipeline":
        """Restrict to a subset (e.g. top-k by importance); refit scaler if X given."""
        for c in self.selected_:
            if c not in cols:
                self.dropped_[c] = "low importance"
        self.selected_ = [c for c in self.selected_ if c in cols]
        if X is not None:
            self._fit_scaler(X)
        return self

    def _fit_scaler(self, X: pd.DataFrame) -> None:
        Z = self._signed_log(self.transform(X.sample(n=min(500_000, len(X)),
                                                     random_state=self.random_state)))
        self.mean_ = Z.mean(axis=0)
        self.std_ = Z.std(axis=0) + 1e-6

    # ------------------------------------------------------------ transform
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Tree-model input: selected columns, NaN -> sentinel, float32."""
        missing = [c for c in self.selected_ if c not in X.columns]
        if missing:
            raise KeyError(f"input is missing required feature columns: {missing}")
        return X[self.selected_].fillna(MISSING_SENTINEL).to_numpy(dtype=np.float32)

    @staticmethod
    def _signed_log(Z: np.ndarray) -> np.ndarray:
        return (np.sign(Z) * np.log1p(np.abs(Z))).astype(np.float32)

    def transform_scaled(self, X: pd.DataFrame) -> np.ndarray:
        """Neural-model input: signed log1p (tames heavy tails) + z-score."""
        Z = self._signed_log(self.transform(X))
        return ((Z - self.mean_) / self.std_).astype(np.float32)

    def report(self) -> pd.DataFrame:
        rows = [{"feature": c, "status": "selected", "reason": ""} for c in self.selected_]
        rows += [{"feature": c, "status": "dropped", "reason": r} for c, r in self.dropped_.items()]
        return pd.DataFrame(rows)
