"""Evaluation on the held-out (natural-distribution) test split.

Produces, per model tag, in ``reports/``:
  * ``metrics_<tag>.json``  - macro/weighted F1, per-class P/R/F1, binary detection metrics
  * ``figures/cm_<tag>.png``  - row-normalised confusion matrix
  * ``figures/roc_<tag>.png`` - one-vs-rest ROC curves with AUC per class
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (auc, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, precision_recall_fscore_support, roc_auc_score, roc_curve)

from .bundle import NIDSBundle  # noqa: E402
from .config import BENIGN, FIGURES_DIR, LABEL_COL, MODELS_DIR, REPORTS_DIR  # noqa: E402
from .dataset import load_test  # noqa: E402


def evaluate_frame(bundle: NIDSBundle, df: pd.DataFrame) -> dict:
    """Score a labelled frame (raw or cleaned). Unknown labels are ignored."""
    y_true = df[LABEL_COL].astype(str).str.strip().to_numpy()
    # optional row weights (our test split down-samples Benign by 2 and stores _w=2)
    sw = df["_w"].to_numpy(dtype=np.float64) if "_w" in df.columns else None
    pred, proba = bundle.predict(df.drop(columns=["_w"], errors="ignore"))
    classes = bundle.classes
    labels_present = [c for c in classes if c in set(y_true)]
    macro = f1_score(y_true, pred, labels=labels_present, average="macro", zero_division=0, sample_weight=sw)
    weighted = f1_score(y_true, pred, labels=labels_present, average="weighted", zero_division=0,
                        sample_weight=sw)
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, labels=labels_present, zero_division=0,
                                                 sample_weight=sw)
    s = pd.Series(y_true).value_counts()
    per_class = {c: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s.get(c, 0)))
                 for i, c in enumerate(labels_present)}

    # SOC view: attack vs benign
    is_attack = y_true != BENIGN
    pred_attack = pred != BENIGN
    wt = np.ones(len(y_true)) if sw is None else sw
    tp = float(wt[is_attack & pred_attack].sum()); fp = float(wt[~is_attack & pred_attack].sum())
    fn = float(wt[is_attack & ~pred_attack].sum()); tn = float(wt[~is_attack & ~pred_attack].sum())
    score = bundle.threat_score(proba)
    binary = dict(
        detection_rate=tp / max(tp + fn, 1), false_positive_rate=fp / max(fp + tn, 1),
        precision=tp / max(tp + fp, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
        roc_auc=(float(roc_auc_score(is_attack, score, sample_weight=sw))
                 if 0 < is_attack.sum() < len(is_attack) else None),
        tp=tp, fp=fp, fn=fn, tn=tn,
    )
    return dict(macro_f1=float(macro), weighted_f1=float(weighted),
                accuracy=float(np.average(pred == y_true, weights=sw)), n=int(len(y_true)),
                weighted_rows=sw is not None, per_class=per_class, binary=binary,
                _y=y_true, _pred=pred, _proba=proba, _labels=labels_present, _sw=sw)


def plot_confusion(y, pred, labels, path, title):
    cm = confusion_matrix(y, pred, labels=labels)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_roc(y, proba, classes, labels, path, title):
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.get_cmap("tab20")
    aucs = {}
    for k, c in enumerate(labels):
        i = classes.index(c)
        yt = (y == c).astype(int)
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        fpr, tpr, _ = roc_curve(yt, proba[:, i])
        aucs[c] = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=1.3, color=cmap(k % 20), label=f"{c} (AUC={aucs[c]:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xscale("log"); ax.set_xlim(1e-6, 1)
    ax.set_xlabel("False positive rate (log)"); ax.set_ylabel("True positive rate")
    ax.set_title(title); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
    return aucs


def evaluate(tag: str, df: pd.DataFrame | None = None, plots: bool = True,
             name: str | None = None) -> dict:
    """Evaluate ``models/<tag>.joblib``; outputs are written under ``name`` (default: tag)."""
    name = name or tag
    split = "test" if df is None else name
    bundle = NIDSBundle.load(MODELS_DIR / f"{tag}.joblib")
    df = load_test() if df is None else df
    res = evaluate_frame(bundle, df)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if plots:
        plot_confusion(res["_y"], res["_pred"], res["_labels"], FIGURES_DIR / f"cm_{name}.png",
                       f"{tag} - normalised confusion matrix ({split})")
        res["roc_auc_per_class"] = plot_roc(res["_y"], res["_proba"], bundle.classes, res["_labels"],
                                            FIGURES_DIR / f"roc_{name}.png", f"{tag} - one-vs-rest ROC ({split})")
    print(classification_report(res["_y"], res["_pred"], labels=res["_labels"], digits=4, zero_division=0,
                                sample_weight=res["_sw"]))
    out = {k: v for k, v in res.items() if not k.startswith("_")}
    out["model"] = bundle.meta
    out["model"].pop("features", None)
    (REPORTS_DIR / f"metrics_{name}.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"[{split}] {tag}: macro-F1={out['macro_f1']:.4f}  binary DR={out['binary']['detection_rate']:.4f} "
          f"FPR={out['binary']['false_positive_rate']:.5f}")
    return out
