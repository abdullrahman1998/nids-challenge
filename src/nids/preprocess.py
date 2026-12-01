"""Phase 1a — chunked cleaning of raw day CSVs into typed Parquet files.

Raw CICFlowMeter CSVs contain:
  * repeated header rows embedded mid-file (``Label == "Label"``),
  * identifier columns in some days only (Flow ID, Src/Dst IP, Src Port),
  * NaN and +/-inf in rate features (Flow Byts/s, Flow Pkts/s) when Flow Duration == 0.

``clean_frame`` is the single source of truth for row-level cleaning and is
reused at inference time (dashboard / hidden test set) so training and serving
see identical transformations.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import pyarrow.parquet as pq

from .config import DAY_FILES, DROP_COLS, LABEL_COL, LABELS, PROCESSED_DIR, RAW_DIR

CHUNK_ROWS = 500_000

# Canonical feature order = the 77 numeric flow features of the standard 80-col files
# (80 minus Timestamp, Label). Filled lazily from the first file processed.
FEATURES_FILE = PROCESSED_DIR / "raw_feature_columns.txt"


def drop_header_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove header lines repeated inside the CSV body (with or without a Label column).

    A row is a header row when at least half of its cells equal their column name.
    """
    if df.empty:
        return df
    names = [str(c).strip() for c in df.columns]
    hits = sum((df[c].astype(str).str.strip() == n).to_numpy() for c, n in zip(df.columns, names))
    mask = hits >= max(1, len(names) // 2)
    return df[~mask] if mask.any() else df


def clean_frame(df: pd.DataFrame, feature_cols: list[str] | None = None) -> pd.DataFrame:
    """Clean a raw CICFlowMeter frame (training or inference).

    - strips column-name whitespace, drops embedded header rows and ID columns
    - coerces every feature to float32; non-parsable -> NaN
    - maps +/-inf -> NaN (imputation happens in the model pipeline)
    - if ``feature_cols`` is given, reindexes to exactly those columns (missing -> NaN)
    """
    df = drop_header_rows(df.rename(columns=lambda c: str(c).strip()))
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    label = df[LABEL_COL].astype(str).str.strip() if LABEL_COL in df.columns else None
    feats = df.drop(columns=[LABEL_COL], errors="ignore")
    if feature_cols is not None:
        feats = feats.reindex(columns=feature_cols)
    feats = feats.apply(pd.to_numeric, errors="coerce").astype(np.float32)
    feats = feats.replace([np.inf, -np.inf], np.nan)
    if label is not None:
        feats[LABEL_COL] = label.values
    return feats.reset_index(drop=True)


def _parquet_path(csv_name: str) -> Path:
    return PROCESSED_DIR / (Path(csv_name).stem + ".parquet")


def _clean_arrow_table(tbl: pa.Table, feature_cols: list[str]) -> pa.Table:
    """Arrow-native equivalent of ``clean_frame`` (~15x faster for bulk processing)."""
    tbl = tbl.rename_columns([c.strip() for c in tbl.column_names])
    tbl = tbl.filter(pc.not_equal(tbl[LABEL_COL], LABEL_COL))
    arrays, names = [], []
    for c in feature_cols:
        if c in tbl.column_names:
            col = pc.cast(tbl[c], pa.float32())
            col = pc.if_else(pc.is_inf(col), pa.scalar(None, pa.float32()), col)
        else:
            col = pa.nulls(tbl.num_rows, pa.float32())
        arrays.append(col)
        names.append(c)
    arrays.append(pc.utf8_trim_whitespace(tbl[LABEL_COL]))
    names.append(LABEL_COL)
    return pa.table(arrays, names=names)


def process_day(csv_name: str, feature_cols: list[str], force: bool = False) -> dict:
    src = RAW_DIR / csv_name
    dst = _parquet_path(csv_name)
    if dst.exists() and not force:
        print(f"[skip] {dst.name} exists")
        return {}
    if not src.exists():
        raise FileNotFoundError(f"{src} missing - run `python main.py download` first")

    with open(src, encoding="utf-8") as fh:
        header = [h.strip() for h in fh.readline().split(",")]
    reader = pv.open_csv(
        src,
        read_options=pv.ReadOptions(block_size=64 << 20),
        # read everything as string: embedded header rows break type inference
        convert_options=pv.ConvertOptions(column_types={h: pa.string() for h in header}),
    )
    tmp = dst.with_suffix(".parquet.tmp")
    writer = None
    counts: dict[str, int] = {}
    t0 = time.time()
    try:
        for batch in reader:
            out = _clean_arrow_table(pa.Table.from_batches([batch]), feature_cols)
            vc = pc.value_counts(out[LABEL_COL]).to_pylist()
            for d in vc:
                counts[d["values"]] = counts.get(d["values"], 0) + d["counts"]
            if writer is None:
                writer = pq.ParquetWriter(tmp, out.schema, compression="zstd")
            writer.write_table(out, row_group_size=CHUNK_ROWS)
    finally:
        if writer is not None:
            writer.close()
    unknown = set(counts) - set(LABELS)
    if unknown:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"unexpected labels in {csv_name}: {unknown}")
    tmp.replace(dst)  # atomic: a crash never leaves a half-written .parquet
    print(f"[done] {dst.name}: {sum(counts.values()):,} rows in {time.time()-t0:.0f}s  {counts}", flush=True)
    return counts


def reference_feature_columns() -> list[str]:
    """77 numeric features, taken from the first standard-format day file."""
    if FEATURES_FILE.exists():
        return FEATURES_FILE.read_text().split("\n")
    head = pd.read_csv(RAW_DIR / DAY_FILES[0], nrows=5)
    head = head.rename(columns=lambda c: str(c).strip())
    cols = [c for c in head.columns if c not in DROP_COLS and c != LABEL_COL]
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FEATURES_FILE.write_text("\n".join(cols))
    return cols


def process_all(force: bool = False, days: list[str] | None = None) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cols = reference_feature_columns()
    for name in days or DAY_FILES:
        process_day(name, cols, force=force)
