"""Print LaTeX table rows from reports/metrics_*.json (paste into paper/main.tex).

Usage:  python paper/make_tables.py rf xgb lgbm mlp ensemble
"""
import json
import sys
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"
NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "lgbm": "LightGBM", "mlp": "MLP",
         "ensemble": "Ensemble"}


def load(tag: str) -> dict:
    return json.loads((REPORTS / f"metrics_{tag}.json").read_text(encoding="utf-8"))


def main(tags: list[str]) -> None:
    ms = {t: load(t) for t in tags if (REPORTS / f"metrics_{t}.json").exists()}
    print("% main table: Model & Macro-F1 & Weighted-F1 & DR & FPR")
    for t, m in ms.items():
        b = m["binary"]
        print(f"{NAMES.get(t, t)} & {m['macro_f1']:.3f} & {m['weighted_f1']:.3f} & "
              f"{b['detection_rate']:.3f} & {b['false_positive_rate']:.4f} \\\\")
    print("\n% per-class F1: Class & " + " & ".join(NAMES.get(t, t) for t in ms))
    classes = list(next(iter(ms.values()))["per_class"])
    for c in classes:
        print(f"{c} & " + " & ".join(f"{m['per_class'][c]['f1']:.3f}" for m in ms.values()) + " \\\\")


if __name__ == "__main__":
    main(sys.argv[1:] or ["rf", "xgb", "lgbm", "mlp", "ensemble"])
