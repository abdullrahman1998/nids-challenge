"""NIDS Challenge — single entry point for the whole pipeline.

Examples
--------
    python main.py all                         # download -> preprocess -> dataset -> eda -> train -> evaluate
    python main.py download                    # resumable; re-run after an interruption
    python main.py preprocess
    python main.py dataset
    python main.py eda
    python main.py train --model lgbm          # rf | xgb | lgbm | mlp
    python main.py train --model ensemble --members lgbm xgb mlp
    python main.py evaluate --tag best
    python main.py predict --input flows.csv --output predictions.csv [--tag best]
    python main.py score --input hidden_test.csv [--tag best]    # labelled CSV -> metrics
    python main.py dashboard
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from nids import config  # noqa: E402

DEFAULT_TAG = "best"


def cmd_download(a):
    from nids.download import download_all
    download_all(a.days)


def cmd_preprocess(a):
    from nids.preprocess import process_all
    process_all(force=a.force, days=a.days)


def cmd_dataset(a):
    from nids.dataset import build
    build()


def cmd_eda(a):
    from nids.eda import run_eda
    run_eda()


def cmd_train(a):
    from nids.train import prepare, promote, train_ensemble, train_one
    prepared = prepare(full=a.full)
    if a.model == "ensemble":
        train_ensemble(a.members, prepared=prepared, tag=a.tag or "ensemble")
    else:
        train_one(a.model, alpha=a.alpha, smote_min=a.smote, prepared=prepared, tag=a.tag)
    if a.promote:
        promote(a.tag or a.model)


def cmd_evaluate(a):
    from nids.evaluate import evaluate
    evaluate(a.tag)


def _read_csv(path):
    import pandas as pd
    from nids.preprocess import drop_header_rows
    df = pd.read_csv(path, dtype=str, low_memory=False)
    return drop_header_rows(df.rename(columns=lambda c: str(c).strip())).reset_index(drop=True)


def cmd_predict(a):
    from nids.bundle import NIDSBundle
    bundle = NIDSBundle.load(config.MODELS_DIR / f"{a.tag}.joblib")
    df = _read_csv(a.input)
    labels, proba = bundle.predict(df)
    out = df.copy()
    out["Predicted"] = labels
    out["Threat Score"] = bundle.threat_score(proba).round(6)
    out.to_csv(a.output, index=False)
    print(f"wrote {len(out):,} predictions to {a.output}")
    print(out["Predicted"].value_counts().to_string())


def cmd_score(a):
    from nids.evaluate import evaluate
    # separate output name so scoring an arbitrary CSV never overwrites the test-split metrics
    evaluate(a.tag, df=_read_csv(a.input), plots=True, name=f"{a.tag}_{Path(a.input).stem}")


def cmd_dashboard(a):
    # headless: skip Streamlit's first-run e-mail prompt, which otherwise blocks startup
    print("Dashboard: http://localhost:8501")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "dashboard.py"),
                    "--server.headless", "true"], check=False)


def cmd_all(a):
    from nids.download import download_all
    from nids.preprocess import process_all
    from nids.dataset import build
    from nids.eda import run_eda
    from nids.train import prepare, promote, train_ensemble, train_one
    from nids.evaluate import evaluate
    download_all()
    process_all()
    build()
    run_eda()
    prepared = prepare()
    for kind in ("rf", "xgb", "lgbm", "mlp"):
        train_one(kind, prepared=prepared, **config.BEST_PARAMS.get(kind, {}))
        evaluate(kind)
    train_ensemble(["rf", "lgbm", "xgb"], prepared=prepared)
    evaluate("ensemble")
    promote("ensemble")


def main(argv=None):
    p = argparse.ArgumentParser(description="CSE-CIC-IDS2018 network intrusion detection pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("download", help="download raw CSVs (resumable)")
    s.add_argument("--days", nargs="*"); s.set_defaults(fn=cmd_download)
    s = sub.add_parser("preprocess", help="clean raw CSVs into parquet")
    s.add_argument("--days", nargs="*"); s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_preprocess)
    sub.add_parser("dataset", help="build train/test splits").set_defaults(fn=cmd_dataset)
    sub.add_parser("eda", help="exploratory figures and tables").set_defaults(fn=cmd_eda)

    s = sub.add_parser("train", help="train a model")
    s.add_argument("--model", choices=["rf", "xgb", "lgbm", "mlp", "ensemble"], default="lgbm")
    s.add_argument("--alpha", type=float, default=0.5, help="class-weight temper (0=natural,1=balanced)")
    s.add_argument("--smote", type=int, default=0, help="SMOTE classes below this many rows (0=off)")
    s.add_argument("--members", nargs="*", default=["xgb", "lgbm", "mlp"])
    s.add_argument("--tag", default=None, help="save name (default: model kind)")
    s.add_argument("--full", action="store_true",
                   help="final model: also train on the held-out test split (cannot be evaluated afterwards)")
    s.add_argument("--promote", action="store_true", help=f"copy result to models/{DEFAULT_TAG}.joblib")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("evaluate", help="evaluate a saved model on the test split")
    s.add_argument("--tag", default=DEFAULT_TAG); s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("predict", help="predict labels for a raw CICFlowMeter CSV")
    s.add_argument("--input", required=True); s.add_argument("--output", default="predictions.csv")
    s.add_argument("--tag", default=DEFAULT_TAG); s.set_defaults(fn=cmd_predict)
    s = sub.add_parser("score", help="score a labelled CSV (e.g. the hidden test set)")
    s.add_argument("--input", required=True); s.add_argument("--tag", default=DEFAULT_TAG)
    s.set_defaults(fn=cmd_score)
    sub.add_parser("dashboard", help="launch the Streamlit dashboard").set_defaults(fn=cmd_dashboard)
    sub.add_parser("all", help="run the full pipeline end to end").set_defaults(fn=cmd_all)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
