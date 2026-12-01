"""Central configuration: paths, dataset constants, and label names."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

S3_BASE = "https://cse-cic-ids2018.s3.amazonaws.com/Processed%20Traffic%20Data%20for%20ML%20Algorithms/"

# Smallest day first so the pipeline can be debugged quickly.
DAY_FILES = [
    "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv",  # sic: bucket spelling
    "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv",
    "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv",
    "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv",
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
]

# Label strings verbatim from the CSVs (do NOT "fix" spelling/casing).
LABELS = [
    "Benign",
    "FTP-BruteForce",
    "SSH-Bruteforce",
    "DoS attacks-GoldenEye",
    "DoS attacks-Slowloris",
    "DoS attacks-Hulk",
    "DoS attacks-SlowHTTPTest",
    "DDoS attacks-LOIC-HTTP",
    "DDOS attack-HOIC",
    "DDOS attack-LOIC-UDP",
    "Brute Force -Web",
    "Brute Force -XSS",
    "SQL Injection",
    "Infilteration",
    "Bot",
]
BENIGN = "Benign"
LABEL_COL = "Label"

# Identifier-like columns: present only in some days (Thuesday-20-02) or leak
# capture-specific information; never used as features.
DROP_COLS = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp"]

RANDOM_STATE = 42

# Hyper-parameters selected by validation macro-F1 (see reports/experiments.jsonl).
# Updated after tuning; used by `python main.py all`.
BEST_PARAMS: dict[str, dict] = {
    "rf": {"alpha": 0.5},
    "xgb": {"alpha": 0.5},
    "lgbm": {"alpha": 0.5},
    "mlp": {"alpha": 0.5},
}
