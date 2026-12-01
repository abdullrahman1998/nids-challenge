"""Phase 2 — training orchestration.

Imbalance strategy (see paper, Methodology):
  * each unique train row carries ``_w`` = number of real flows it represents;
  * class re-weighting is *tempered*:  w_i = _w_i * W_c^(-alpha), where W_c is the
    total weight of class c. alpha=0 keeps the natural prior, alpha=1 fully
    balances classes; intermediate values trade benign precision for attack recall
    and are tuned on validation macro-F1;
  * optional SMOTE for the rarest classes (web attacks) adds synthetic diversity;
  * per-class decision biases are tuned on validation to maximise macro-F1.

Validation is always scored with the natural weights ``_w`` so it estimates the
macro-F1 on real (imbalanced) traffic.
"""
from __future__ import annotations

import gc
import json
import time

import numpy as np
import pandas as pd

from .bundle import NIDSBundle
from .config import BENIGN, FIGURES_DIR, LABEL_COL, LABELS, MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from .dataset import WEIGHT_COL, load_train
from .features import FeaturePipeline
from .models import EnsembleModel, LightGBMModel, MLPModel, RandomForestModel, XGBoostModel

VAL_FRAC = 0.15


# ----------------------------------------------------------------- data prep
def class_weights(y: np.ndarray, w: np.ndarray, n_classes: int, alpha: float) -> np.ndarray:
    tot = np.bincount(y, weights=w, minlength=n_classes).astype(np.float64)
    cw = np.where(tot > 0, np.power(np.maximum(tot, 1e-9), -alpha), 0.0)
    return cw


def apply_smote(X, y, w, min_count: int, seed: int = RANDOM_STATE):
    """Oversample classes with fewer than ``min_count`` unique rows up to min_count.

    Synthetic rows get the class's mean weight; the class's total weight is then
    rescaled to its original value, so SMOTE adds diversity without changing the
    effective class prior (which is controlled by ``alpha``).
    """
    from imblearn.over_sampling import SMOTE
    counts = np.bincount(y)
    targets = {c: min_count for c, n in enumerate(counts) if 0 < n < min_count}
    small = [c for c in targets if counts[c] >= 2]
    if not small:
        return X, y, w
    k = int(max(1, min(5, min(counts[c] for c in small) - 1)))
    mask = np.isin(y, small)
    # SMOTE only needs the minority rows + a token majority sample for its API
    other = np.flatnonzero(~mask)[:1000]
    idx = np.concatenate([np.flatnonzero(mask), other])
    sm = SMOTE(sampling_strategy={c: targets[c] for c in small}, k_neighbors=k, random_state=seed)
    Xr, yr = sm.fit_resample(X[idx], y[idx])
    Xs, ys = Xr[len(idx):], yr[len(idx):]  # synthetic tail
    ws = np.empty(len(ys), dtype=np.float32)
    w = w.copy()
    for c in small:
        orig_tot = w[y == c].sum()
        ws[ys == c] = w[y == c].mean()
        scale = orig_tot / (orig_tot + ws[ys == c].sum())
        w[y == c] *= scale
        ws[ys == c] *= scale
    print(f"  SMOTE: +{len(ys):,} synthetic rows for {[LABELS_SAFE(c) for c in small]}")
    return np.vstack([X, Xs]), np.concatenate([y, ys]), np.concatenate([w, ws])


_CLASSES: list[str] = []


def LABELS_SAFE(c: int) -> str:  # noqa: N802 - helper for log messages
    return _CLASSES[c] if c < len(_CLASSES) else str(c)


def _final_frame(test_benign_keep: float = 0.25, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Train + test split combined, for the final (leaderboard) model.

    Test Benign is subsampled (weights scaled up accordingly) to stay within RAM, then
    identical (features, label) rows are collapsed with summed multiplicity weights,
    exactly as for the training split.
    """
    from .dataset import load_test
    te = load_test()
    rng = np.random.default_rng(seed)
    ben = (te[LABEL_COL] == BENIGN).to_numpy()
    keep = ~ben | (rng.random(len(te)) < test_benign_keep)
    te = te[keep]
    te.loc[te[LABEL_COL] == BENIGN, WEIGHT_COL] = te.loc[te[LABEL_COL] == BENIGN, WEIGHT_COL] / test_benign_keep
    df = pd.concat([load_train(), te], ignore_index=True)
    del te
    gc.collect()
    h = pd.util.hash_pandas_object(df.drop(columns=[WEIGHT_COL]), index=False).to_numpy()
    w = pd.Series(df[WEIGHT_COL].to_numpy(np.float64)).groupby(h).sum()
    first = pd.Series(np.arange(len(df))).groupby(h).first()
    df = df.iloc[first.to_numpy()].reset_index(drop=True)
    df[WEIGHT_COL] = w.loc[first.index].to_numpy(np.float32)
    print(f"[final] train+test combined: {len(df):,} unique rows")
    return df


def prepare(seed: int = RANDOM_STATE, full: bool = False):
    """Load train parquet, fit FeaturePipeline, split train/val (hash group split).

    ``full=True`` also folds in the held-out test split (final leaderboard model);
    such models cannot be evaluated on the test split any more.
    """
    global _CLASSES
    df = _final_frame() if full else load_train()
    present = [l for l in LABELS if l in set(df[LABEL_COL].unique())]
    _CLASSES = present
    y_all = df[LABEL_COL].map({l: i for i, l in enumerate(present)}).to_numpy(np.int64)
    w_all = df[WEIGHT_COL].to_numpy(np.float32)
    X_df = df.drop(columns=[LABEL_COL, WEIGHT_COL])
    del df
    # Group split on the feature-vector hash: rows sharing a feature vector but
    # carrying different labels (FTP-BruteForce vs DoS-SlowHTTPTest) must stay
    # together, otherwise validation would misjudge their inherent ambiguity.
    # NB: the train/test split already used ``h % 10_000``; use the independent
    # high 32 bits here, otherwise (almost) no train row could land in validation.
    h = pd.util.hash_pandas_object(X_df, index=False).to_numpy()
    is_val = ((h >> np.uint64(32)) % np.uint64(10_000)) < VAL_FRAC * 10_000
    idx_tr, idx_va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    pipe = FeaturePipeline().fit(X_df.iloc[idx_tr])
    # Transform each split directly (avoids holding a full copy plus two slices:
    # peak RAM matters on an 8 GB machine).
    X_tr = pipe.transform(X_df.iloc[idx_tr])
    X_va = pipe.transform(X_df.iloc[idx_va])
    del X_df
    gc.collect()
    data = dict(X_tr=X_tr, y_tr=y_all[idx_tr], w_tr=w_all[idx_tr],
                X_va=X_va, y_va=y_all[idx_va], w_va=w_all[idx_va])
    return pipe, present, data


# -------------------------------------------------------------- bias tuning
def macro_f1(y, pred, w, n_classes):
    """Weighted macro-F1 over classes present in ``y`` (fast numpy version)."""
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    cm = np.bincount(y * n_classes + pred, weights=w, minlength=n_classes * n_classes)
    cm = cm.reshape(n_classes, n_classes)
    tp = np.diag(cm)
    support, predicted = cm.sum(1), cm.sum(0)
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    present = support > 0
    return float(f1[present].mean())


def tune_bias(proba, y, w, n_classes, grid=np.linspace(-4, 4, 33), rounds: int = 3):
    """Coordinate ascent on per-class log-probability offsets (val macro-F1).

    For class ``c`` only the comparison "score_c vs best other class" changes, so the
    best other class is computed once per coordinate step and every grid value is
    evaluated with a cheap ``where`` instead of a full arg-max (same result, ~10x faster).
    """
    logp = np.log(np.clip(proba, 1e-12, 1.0))
    y = np.asarray(y)
    b = np.zeros(n_classes)
    best = macro_f1(y, (logp + b).argmax(1), w, n_classes)
    base = best
    cols = np.arange(n_classes)
    for _ in range(rounds):
        improved = False
        for c in range(n_classes):
            s = logp + b
            others = s[:, cols != c]
            j = others.argmax(1)
            m = others[np.arange(len(s)), j]
            other_idx = np.where(j >= c, j + 1, j)  # map back to class ids
            lc = logp[:, c]
            for g in grid:
                sc = lc + g
                pred = np.where((sc > m) | ((sc == m) & (c < other_idx)), c, other_idx)
                f = macro_f1(y, pred, w, n_classes)
                if f > best + 1e-5:
                    best, improved = f, True
                    b = b.copy(); b[c] = g
        if not improved:
            break
    return b, base, best


# --------------------------------------------------------------------- fit
def build_model(kind: str, n_classes: int, pipe, params: dict | None = None):
    params = params or {}
    if kind == "rf":
        return RandomForestModel(**params)
    if kind == "xgb":
        return XGBoostModel(n_classes, **params)
    if kind == "lgbm":
        return LightGBMModel(n_classes, **params)
    if kind == "mlp":
        return MLPModel(n_classes, pipe, **params)
    raise ValueError(f"unknown model kind {kind!r}")


def train_one(kind: str, alpha: float = 0.5, smote_min: int = 0, params: dict | None = None,
              prepared=None, save: bool = True, tag: str | None = None):
    t0 = time.time()
    pipe, classes, d = prepared or prepare()
    n = len(classes)
    cw = class_weights(d["y_tr"], d["w_tr"], n, alpha)
    X, y = d["X_tr"], d["y_tr"]
    w = (d["w_tr"] * cw[y]).astype(np.float32)
    if smote_min:
        X, y, w = apply_smote(X, y, w, smote_min)
    w = w / w.mean()
    w_va = (d["w_va"] * cw[d["y_va"]]).astype(np.float32)  # for early-stopping loss only
    w_va = w_va / w_va.mean()

    print(f"[train] {kind} alpha={alpha} smote_min={smote_min} rows={len(y):,} feats={X.shape[1]}")
    if kind == "mlp":  # the MLP early-stops on val macro-F1: use the natural-distribution weights
        w_va = d["w_va"]
    model = build_model(kind, n, pipe, params).fit(X, y, w, d["X_va"], d["y_va"], w_va)
    proba = model.predict_proba(d["X_va"])
    bias, f1_raw, f1_tuned = tune_bias(proba, d["y_va"], d["w_va"], n)
    elapsed = time.time() - t0
    print(f"[val] {kind}: macro-F1 raw={f1_raw:.4f} bias-tuned={f1_tuned:.4f} ({elapsed:.0f}s)")

    meta = dict(kind=kind, alpha=alpha, smote_min=smote_min, params=params or {},
                val_macro_f1_raw=f1_raw, val_macro_f1=f1_tuned, train_seconds=elapsed,
                n_features=X.shape[1], features=pipe.selected_)
    bundle = NIDSBundle(pipe, model, classes, bias, meta)
    if save:
        name = tag or kind
        bundle.save(MODELS_DIR / f"{name}.joblib")
        np.save(MODELS_DIR / f"{name}_valproba.npy", proba.astype(np.float32))
        _log_experiment(meta | {"tag": name})
    return bundle, proba


def train_ensemble(member_tags: list[str], prepared=None, tag: str = "ensemble"):
    """Soft-vote ensemble; member weights grid-searched on validation macro-F1."""
    import itertools
    import math
    pipe, classes, d = prepared or prepare()
    n = len(classes)
    members = [NIDSBundle.load(MODELS_DIR / f"{t}.joblib") for t in member_tags]
    probas = [np.load(MODELS_DIR / f"{t}_valproba.npy") for t in member_tags]

    def blend(wts):
        return sum(wt * pr for wt, pr in zip(wts, probas) if wt) / sum(wts)

    # Every distinct weight vector (scaled duplicates such as (2,2,2) == (1,1,1) skipped),
    # each with its own per-class bias tuning.
    cands = [w for w in itertools.product([0, 1, 2, 3], repeat=len(members))
             if sum(w) and math.gcd(*w) == 1]
    best = (-1, None, None)
    for wts in cands:
        b, _, f = tune_bias(blend(wts), d["y_va"], d["w_va"], n, rounds=2)
        if f > best[0]:
            best = (f, wts, b)
            print(f"  weights={wts} tuned macro-F1={f:.4f}", flush=True)
    f, wts, b = best
    print(f"[val] ensemble weights={dict(zip(member_tags, wts))} macro-F1={f:.4f}")
    keep = [(m.model, wt) for m, wt in zip(members, wts) if wt > 0]
    model = EnsembleModel([m for m, _ in keep], [wt for _, wt in keep])
    meta = dict(kind="ensemble", members=member_tags, weights=list(wts), val_macro_f1=f,
                features=pipe.selected_)
    bundle = NIDSBundle(members[0].pipeline, model, classes, b, meta)
    bundle.save(MODELS_DIR / f"{tag}.joblib")
    _log_experiment(meta | {"tag": tag})
    return bundle


def _log_experiment(meta: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rec = {k: v for k, v in meta.items() if k != "features"}
    rec["timestamp"] = pd.Timestamp.now().isoformat(timespec="seconds")
    with open(REPORTS_DIR / "experiments.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def promote(tag: str, to: str = "best") -> None:
    """Copy a trained bundle to ``models/<to>.joblib`` (the dashboard default)."""
    import shutil
    src = MODELS_DIR / f"{tag}.joblib"
    tmp = MODELS_DIR / f"{to}.joblib.tmp"
    shutil.copyfile(src, tmp)
    tmp.replace(MODELS_DIR / f"{to}.joblib")
    # carry the test-split metrics and figures along, for the dashboard's model card
    for a, b in [(REPORTS_DIR / f"metrics_{tag}.json", REPORTS_DIR / f"metrics_{to}.json"),
                 (FIGURES_DIR / f"cm_{tag}.png", FIGURES_DIR / f"cm_{to}.png"),
                 (FIGURES_DIR / f"roc_{tag}.png", FIGURES_DIR / f"roc_{to}.png")]:
        if a.exists():
            shutil.copyfile(a, b)
    print(f"[promote] {src.name} -> {to}.joblib")
