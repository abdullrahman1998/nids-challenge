"""Phase 1b — build train/test sets across all days with bounded memory.

Design choices (documented in the paper):
  * **Leakage-safe split.** Each row is assigned to train/test by a hash of its
    feature values, so exact duplicate flows (very common in DoS days) can never
    straddle the split and inflate test scores.
  * **Natural test distribution.** The test split keeps every attack flow and half
    of the Benign flows; Benign rows carry weight 2 so weighted metrics reflect the
    original class proportions (an unseen sample of real traffic).
  * **Bounded train set.** Benign is uniformly subsampled to a target size and
    each attack class is capped, keeping the train matrix within ~1 GB of RAM.
    Remaining imbalance is handled at model level (class weights / SMOTE).
  * **De-duplication with multiplicity weights.** Identical (features, label) rows
    in the train split are collapsed into one row carrying a weight, preserving
    the class priors while shrinking the matrix (DoS days are highly redundant).
    Note: FTP-BruteForce and DoS-SlowHTTPTest share >99.99% of their feature
    vectors and are therefore not separable from flow features alone.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import DAY_FILES, LABEL_COL, PROCESSED_DIR, RANDOM_STATE

TRAIN_PATH = PROCESSED_DIR / "train.parquet"
TEST_PATH = PROCESSED_DIR / "test.parquet"
STATS_PATH = PROCESSED_DIR / "dataset_stats.json"
WEIGHT_COL = "_w"  # estimated number of real flows a unique train row represents

TEST_HASH_FRAC = 0.20      # share of hash space reserved for the test split
TEST_BENIGN_KEEP = 0.50    # Benign subsample within the test split (memory); attacks kept 100%
BENIGN_TRAIN_TARGET = 1_000_000
ATTACK_TRAIN_CAP = 300_000


def day_parquets() -> list:
    paths = [PROCESSED_DIR / (n.rsplit(".", 1)[0] + ".parquet") for n in DAY_FILES]
    present = [p for p in paths if p.exists()]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        print(f"[warn] {len(missing)} day(s) not processed yet: {missing}")
    if not present:
        raise FileNotFoundError("no processed day files; run `python main.py preprocess`")
    return present


def label_counts(paths) -> pd.Series:
    total = pd.Series(dtype="int64")
    for p in paths:
        vc = pq.read_table(p, columns=[LABEL_COL]).column(0).to_pandas().value_counts()
        total = total.add(vc, fill_value=0)
    return total.astype("int64").sort_values(ascending=False)


def _row_hash(feats: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(feats, index=False).to_numpy()


def build(seed: int = RANDOM_STATE) -> dict:
    paths = day_parquets()
    counts = label_counts(paths)
    print("full-data label counts:\n" + counts.to_string())

    train_pool = counts * (1 - TEST_HASH_FRAC)
    keep_p = {
        lbl: min(1.0, (BENIGN_TRAIN_TARGET if lbl == "Benign" else ATTACK_TRAIN_CAP) / n)
        for lbl, n in train_pool.items()
    }
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []

    for p in paths:
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg).to_pandas()
            feats = df.drop(columns=[LABEL_COL])
            h = _row_hash(feats)
            is_test = (h % 10_000) < TEST_HASH_FRAC * 10_000
            u = rng.random(len(df))

            is_benign = (df[LABEL_COL] == "Benign").to_numpy()
            test_mask = is_test & (~is_benign | (u < TEST_BENIGN_KEEP))
            p_keep = df[LABEL_COL].map(keep_p).to_numpy()
            train_mask = ~is_test & (u < p_keep)

            te = df[test_mask].copy()
            te[WEIGHT_COL] = np.where(is_benign[test_mask], 1.0 / TEST_BENIGN_KEEP, 1.0).astype("float32")
            test_parts.append(te)
            tr = df[train_mask].copy()
            tr["_h"] = h[train_mask]
            train_parts.append(tr)
        print(f"[split] {p.name}", flush=True)

    train = pd.concat(train_parts, ignore_index=True)
    del train_parts
    n_before = len(train)
    # Collapse duplicates but keep their multiplicity, re-scaled by the inverse
    # sampling probability, so WEIGHT_COL estimates how many real flows each
    # unique row stands for. Class re-weighting is applied later, at fit time.
    mult = train.groupby(["_h", LABEL_COL], sort=False).size().rename("_n")
    train = train.drop_duplicates(subset=["_h", LABEL_COL])
    train = train.join(mult, on=["_h", LABEL_COL])
    inv_p = train[LABEL_COL].map({k: 1.0 / v for k, v in keep_p.items()}).astype("float32")
    train[WEIGHT_COL] = (train.pop("_n").astype("float32") * inv_p).astype("float32")
    train = train.drop(columns="_h")
    train = train.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test = pd.concat(test_parts, ignore_index=True)
    del test_parts

    train.to_parquet(TRAIN_PATH, compression="zstd", index=False)
    test.to_parquet(TEST_PATH, compression="zstd", index=False)

    # Conflicting duplicates: identical features with different labels (label noise).
    stats = {
        "full_counts": counts.to_dict(),
        "train_counts": train[LABEL_COL].value_counts().to_dict(),
        "train_weighted_counts": train.groupby(LABEL_COL)[WEIGHT_COL].sum().round().astype(int).to_dict(),
        "test_counts": test[LABEL_COL].value_counts().to_dict(),
        "train_duplicates_removed": int(n_before - len(train)),
        "params": {
            "test_hash_frac": TEST_HASH_FRAC, "test_benign_keep": TEST_BENIGN_KEEP,
            "benign_train_target": BENIGN_TRAIN_TARGET, "attack_train_cap": ATTACK_TRAIN_CAP,
            "seed": seed,
        },
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2))
    print(f"train {train.shape}, test {test.shape}, dup removed {stats['train_duplicates_removed']:,}")
    print("train counts:\n" + train[LABEL_COL].value_counts().to_string())
    print("test counts:\n" + test[LABEL_COL].value_counts().to_string())
    return stats


def load_train() -> pd.DataFrame:
    return pd.read_parquet(TRAIN_PATH)


def load_test() -> pd.DataFrame:
    return pd.read_parquet(TEST_PATH)
