"""Fast unit tests (no dataset download needed):  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nids.bundle import NIDSBundle  # noqa: E402
from nids.features import MISSING_SENTINEL, FeaturePipeline  # noqa: E402
from nids.models import LightGBMModel, MLPModel  # noqa: E402
from nids.preprocess import clean_frame, drop_header_rows  # noqa: E402
from nids.train import apply_smote, class_weights, tune_bias  # noqa: E402

COLS = ["Dst Port", "Protocol", "Flow Duration", "Flow Byts/s", "Tot Fwd Pkts", "Subflow Fwd Pkts", "Const"]


def _raw(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(["Benign", "Bot", "SSH-Bruteforce"], size=n, p=[0.7, 0.2, 0.1])
    port = np.where(y == "SSH-Bruteforce", 22, np.where(y == "Bot", 8080, rng.integers(1, 65535, n)))
    pk = rng.integers(1, 100, n) + (y == "Bot") * 50
    df = pd.DataFrame({"Flow ID": "x", "Src IP": "1.2.3.4", "Dst Port": port.astype(str), "Protocol": "6",
                       "Timestamp": "01/03/2018 08:00:00", "Flow Duration": rng.integers(0, 1000, n).astype(str),
                       "Flow Byts/s": rng.random(n).astype(str), "Tot Fwd Pkts": pk.astype(str),
                       "Subflow Fwd Pkts": pk.astype(str), "Const": "0", "Label": y})
    df.loc[3, "Flow Byts/s"] = "Infinity"
    df.loc[4, "Flow Byts/s"] = "NaN"
    header = pd.DataFrame([dict(zip(df.columns, df.columns))])
    return pd.concat([df.iloc[:10], header, df.iloc[10:]], ignore_index=True)


def test_clean_frame_drops_headers_ids_and_inf():
    out = clean_frame(_raw())
    assert len(out) == 400                       # embedded header row removed
    assert "Flow ID" not in out and "Src IP" not in out and "Timestamp" not in out
    assert out["Flow Byts/s"].isna().sum() == 2  # inf and NaN -> NaN
    assert out.drop(columns="Label").dtypes.eq(np.float32).all()


def test_header_rows_removed_without_label_column():
    assert len(drop_header_rows(_raw().drop(columns=["Label"]))) == 400


def test_clean_frame_reindexes_to_training_columns():
    out = clean_frame(_raw().drop(columns=["Label"]), feature_cols=COLS + ["Missing Col"])
    assert list(out.columns) == COLS + ["Missing Col"]
    assert out["Missing Col"].isna().all()


def test_feature_pipeline_drops_constant_and_redundant():
    X = clean_frame(_raw()).drop(columns="Label")
    fp = FeaturePipeline(corr_sample=1000).fit(X)
    assert "Const" not in fp.selected_
    assert "Subflow Fwd Pkts" not in fp.selected_   # alias of Tot Fwd Pkts
    Z = fp.transform(X)
    assert not np.isnan(Z).any() and (Z == MISSING_SENTINEL).any()
    assert np.isfinite(fp.transform_scaled(X)).all()


def test_class_weights_tempering():
    y = np.array([0] * 90 + [1] * 10)
    w = np.ones(100)
    assert np.allclose(class_weights(y, w, 2, 0.0), [1, 1])
    cw = class_weights(y, w, 2, 1.0)
    assert np.isclose(cw[0] * 90, cw[1] * 10)       # alpha=1 -> balanced totals


def test_smote_preserves_class_total_weight():
    rng = np.random.default_rng(0)
    X = rng.random((120, 4)).astype(np.float32)
    y = np.array([0] * 100 + [1] * 20)
    w = np.ones(120, dtype=np.float32)
    X2, y2, w2 = apply_smote(X, y, w, min_count=60)
    assert (y2 == 1).sum() == 60
    assert np.isclose(w2[y2 == 1].sum(), 20, rtol=1e-4)


def test_tune_bias_never_decreases_f1():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 500)
    p = rng.dirichlet(np.ones(3), 500)
    p[np.arange(500), y] += 0.3
    p /= p.sum(1, keepdims=True)
    b, base, best = tune_bias(p, y, np.ones(500), 3)
    assert best >= base


@pytest.mark.parametrize("kind", ["lgbm", "mlp"])
def test_bundle_end_to_end(tmp_path, kind):
    raw = _raw(600)
    clean = clean_frame(raw)
    classes = ["Benign", "Bot", "SSH-Bruteforce"]
    y = clean["Label"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    X_df = clean.drop(columns="Label")
    fp = FeaturePipeline(corr_sample=1000).fit(X_df)
    X = fp.transform(X_df)
    w = np.ones(len(y), dtype=np.float32)
    if kind == "lgbm":
        m = LightGBMModel(3, n_estimators=30, num_leaves=7, min_child_samples=5)
    else:
        m = MLPModel(3, fp, hidden=(16,), max_epochs=3, batch_size=128)
    m.fit(X, y, w, X, y, w)
    b = NIDSBundle(fp, m, classes, meta={"kind": kind})
    path = tmp_path / "m.joblib"
    b.save(path)
    b2 = NIDSBundle.load(path)
    unlabelled = drop_header_rows(raw.drop(columns=["Label"]))  # as main.py / dashboard read it
    labels, proba = b2.predict(unlabelled)
    assert len(labels) == 600 and proba.shape == (600, 3)
    assert np.allclose(proba.sum(1), 1, atol=1e-4)
    if kind == "lgbm":
        assert (labels == clean["Label"].to_numpy()).mean() > 0.9


def _tune_bias_reference(proba, y, w, n, grid=np.linspace(-4, 4, 33), rounds=3):
    """Straightforward (slow) coordinate ascent, used to check the fast version."""
    from nids.train import macro_f1
    logp = np.log(np.clip(proba, 1e-12, 1.0))
    b = np.zeros(n)
    best = macro_f1(y, (logp + b).argmax(1), w, n)
    for _ in range(rounds):
        improved = False
        for c in range(n):
            for g in grid:
                t = b.copy(); t[c] = g
                f = macro_f1(y, (logp + t).argmax(1), w, n)
                if f > best + 1e-5:
                    best, b, improved = f, t, True
        if not improved:
            break
    return b, best


def test_tune_bias_matches_reference():
    from nids.train import tune_bias
    rng = np.random.default_rng(0)
    n, N = 6, 3000
    y = rng.choice(n, N, p=[0.6, 0.2, 0.1, 0.05, 0.03, 0.02])
    logits = rng.normal(size=(N, n)) + 1.5 * np.eye(n)[y]
    proba = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    w = rng.uniform(0.5, 2.0, N)
    b_fast, _, f_fast = tune_bias(proba, y, w, n)
    b_ref, f_ref = _tune_bias_reference(proba, y, w, n)
    assert np.allclose(b_fast, b_ref) and abs(f_fast - f_ref) < 1e-12
