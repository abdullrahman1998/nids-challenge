"""Exploratory data analysis: figures and tables for the paper / dashboard.

Outputs (``reports/`` and ``reports/figures/``):
  * class_distribution.png  - full-data label counts (log scale)
  * missing_values.csv      - NaN/inf share per feature in the train split
  * feature_selection.csv   - selected/dropped features with reasons
  * mutual_information.png  - top features by mutual information with the label
  * correlation.png         - Spearman correlation of the selected features
  * label_conflicts.csv     - feature vectors that occur under several labels
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402

from .config import FIGURES_DIR, LABEL_COL, RANDOM_STATE, REPORTS_DIR  # noqa: E402
from .dataset import STATS_PATH, WEIGHT_COL, load_train  # noqa: E402
from .features import FeaturePipeline  # noqa: E402


def run_eda(sample: int = 300_000) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads(STATS_PATH.read_text())

    # 1) class distribution of the full dataset
    full = pd.Series(stats["full_counts"]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(full.index, full.values, color=["#4C72B0" if i != "Benign" else "#8C8C8C" for i in full.index])
    ax.set_xscale("log"); ax.set_xlabel("flows (log scale)")
    ax.set_title(f"CSE-CIC-IDS2018 class distribution ({full.sum():,} flows)")
    for y, v in enumerate(full.values):
        ax.text(v * 1.1, y, f"{v:,} ({v / full.sum():.3%})", va="center", fontsize=7)
    ax.set_xlim(right=full.max() * 30)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=200); plt.close(fig)

    df = load_train()
    X = df.drop(columns=[LABEL_COL, WEIGHT_COL])

    # 2) missing / infinite (inf already mapped to NaN during cleaning)
    miss = X.isna().mean().sort_values(ascending=False)
    miss[miss > 0].rename("nan_or_inf_share").to_csv(REPORTS_DIR / "missing_values.csv")

    # 3) feature selection report
    pipe = FeaturePipeline().fit(X)
    pipe.report().to_csv(REPORTS_DIR / "feature_selection.csv", index=False)

    # 4) mutual information on a class-stratified sample
    per_class = max(1, sample // df[LABEL_COL].nunique())
    rng = np.random.default_rng(RANDOM_STATE)
    idx = np.concatenate([rng.permutation(ix)[:per_class]
                          for ix in df.groupby(LABEL_COL).indices.values()])
    s = df.iloc[np.sort(idx)]
    Xs = pipe.transform(s.drop(columns=[LABEL_COL, WEIGHT_COL]))
    mi = mutual_info_classif(Xs, s[LABEL_COL].to_numpy(), random_state=RANDOM_STATE)
    mi = pd.Series(mi, index=pipe.selected_).sort_values(ascending=False)
    mi.rename("mutual_information").to_csv(REPORTS_DIR / "mutual_information.csv")
    top = mi.head(25)[::-1]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(top.index, top.values, color="#4C72B0")
    ax.set_xlabel("mutual information with Label (nats)")
    ax.set_title("Top-25 features by mutual information")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "mutual_information.png", dpi=200); plt.close(fig)

    # 5) correlation of selected features
    corr = pd.DataFrame(Xs, columns=pipe.selected_).rank().corr()
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(corr.fillna(0).to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=6)
    ax.set_title("Spearman correlation of selected features")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "correlation.png", dpi=200); plt.close(fig)

    # 6) label conflicts: same feature vector, different labels
    h = pd.util.hash_pandas_object(X, index=False)
    g = pd.DataFrame({"h": h.values, "label": df[LABEL_COL].values, "w": df[WEIGHT_COL].values})
    multi = g.groupby("h")["label"].nunique()
    conf = g[g.h.isin(multi[multi > 1].index)]
    tab = conf.groupby("label")["w"].sum().round().astype(int).sort_values(ascending=False)
    tot = g.groupby("label")["w"].sum()
    out = pd.DataFrame({"conflicting_flows": tab, "share_of_class": (tab / tot[tab.index]).round(4)})
    out.to_csv(REPORTS_DIR / "label_conflicts.csv")
    print("[eda] label conflicts (estimated flows whose feature vector also appears under another label):")
    print(out.to_string())
    print(f"[eda] wrote figures to {FIGURES_DIR}")
