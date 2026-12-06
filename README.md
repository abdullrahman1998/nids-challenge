# Network Intrusion Detection — CSE-CIC-IDS2018

Multi-class network intrusion detection (15 classes) on the CSE-CIC-IDS2018 CICFlowMeter
flow features, optimised for **macro F1**. The repository contains the full pipeline:
resumable data download → chunked cleaning → leakage-safe dataset construction →
feature selection → imbalance-aware gradient boosting / neural models → evaluation →
a Streamlit **Threat Report** dashboard.

**Live demo:** https://super-intrusion-detector.streamlit.app/ (click *Use sample traffic*, or upload a CICFlowMeter CSV).

```
Raw CSVs ──► Phase 1: data engineering ──► Phase 2: models ──► Phase 3: dashboard
             (clean, split, select,          (RF, XGBoost,        (CSV upload →
              weight imbalance)               LightGBM, MLP,       threat report)
                                              ensemble)
```

## Quick start

Requires **Python 3.12** and about 8 GB RAM. You need about 20 GB of disk if you rebuild from raw data.

```bash
git clone https://github.com/abdullrahman1998/nids-challenge.git && cd nids-challenge
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

pytest -q                       # fast unit tests, no data needed
python main.py all              # full pipeline: download → … → models/best.joblib
python main.py dashboard        # open http://localhost:8501
```

`python main.py all` downloads about 7 GB, then trains and evaluates every model. Each step
can also be run on its own:

| Command | What it does |
|---|---|
| `python main.py download` | Fetch the 10 day-CSVs from the public S3 bucket. **Resumable**: re-run after any interruption. |
| `python main.py preprocess` | Chunked cleaning of each CSV → `data/processed/*.parquet` (atomic writes). |
| `python main.py dataset` | Build `train.parquet` / `test.parquet` across all days. |
| `python main.py eda` | Figures and tables in `reports/` (class distribution, mutual information, correlation, label conflicts). |
| `python main.py train --model {rf,xgb,lgbm,mlp}` | Train one model. Options: `--alpha` (class-weight temper), `--smote N`, `--tag`, `--promote`. |
| `python main.py train --model ensemble --members xgb lgbm mlp` | Soft-voting ensemble, with weights tuned on validation. |
| `python main.py evaluate --tag best` | Test-split metrics, confusion matrix and ROC curves. |
| `python main.py predict --input flows.csv --output out.csv` | Classify any raw CICFlowMeter CSV. |
| `python main.py score --input hidden_test.csv` | Score a **labelled** CSV, for example the hidden test set. |

### Scoring the hidden test set
```bash
python main.py score   --input path/to/hidden_test.csv          # macro-F1 + per-class report
python main.py predict --input path/to/hidden_test.csv --output predictions.csv
```
The bundle (`models/best.joblib`) contains the cleaning, feature selection, model and
decision biases. Raw CSVs can be passed as they are. Header lines repeated inside the file,
identifier columns (Flow ID, IPs, ports, Timestamp), `inf`/`NaN` values and
column-name whitespace are all handled.

## Method summary

**Phase 1: data engineering** (`src/nids/preprocess.py`, `dataset.py`, `features.py`)
* Cleaning: repeated in-file header rows are removed. ID and time columns are dropped
  (they would leak the capture setup). All 78 features are cast to float32. `±inf` is
  mapped to NaN, and NaN is then imputed with the sentinel −1. Rate features are only
  undefined when `Flow Duration = 0`.
* Leakage-safe split: rows go to train or test by a **hash of their feature vector**, so
  duplicate flows (very common in DoS traffic) never appear on both sides.
* Imbalance: Benign is subsampled and attack classes are capped. Duplicates are collapsed
  into **multiplicity weights**, so the class priors are preserved. Class weights are
  *tempered*, w = n · W_c^(−α), with α tuned on validation. SMOTE is available for the
  rarest classes, and per-class **decision biases** are tuned for macro-F1.
* Feature selection: 78 → 49 features. Constant features are removed, along with redundant
  ones (|Spearman ρ| > 0.99, which covers CICFlowMeter aliases such as
  `Subflow Fwd Pkts ≡ Tot Fwd Pkts`). Relevance is ranked by mutual information.

**Phase 2: models** (`src/nids/models.py`, `train.py`)
Random Forest (baseline), XGBoost, LightGBM, a PyTorch MLP (signed-log + z-score inputs,
weighted cross-entropy, early stopping on validation macro-F1) and a soft-voting ensemble.

**Phase 3: dashboard** (`app/dashboard.py`)
Upload a CSV and get KPIs, an alert banner, per-class and severity charts, the most-targeted
ports, a sortable malicious-flow table and a CSV export. If the file has labels, the
dashboard also shows a live confusion matrix and macro-F1.

### Dataset caveats found during EDA
* **FTP-BruteForce and DoS-SlowHTTPTest share > 99.99 % of their feature vectors.** They
  are inseparable from flow features alone. Per-vector label frequencies still differ, and
  the weighted training lets the model choose the majority label for each vector.
* Several day files are truncated at 1,048,575 rows, the Excel row limit, in the source
  bucket itself.
* `Infilteration` traffic is largely indistinguishable from Benign at the flow level.

## Results
Test split: every attack flow from the hash-held-out 20% plus 50% of its Benign flows, with Benign
weighted ×2 so that the metrics reflect the natural class distribution. DR and FPR are for attack-vs-Benign detection.

| Model | Val macro-F1 (raw → bias-tuned) | **Test macro-F1** | Weighted-F1 | DR | FPR |
|---|---|---|---|---|---|
| Random Forest | 0.734 → 0.802 | 0.838 | 0.986 | 0.954 | 0.77% |
| XGBoost | 0.782 → 0.826 | 0.849 | 0.986 | 0.953 | 0.65% |
| LightGBM | 0.726 → 0.799 | 0.836 | 0.986 | 0.953 | 0.70% |
| MLP | 0.736 → 0.787 | 0.784 | 0.985 | 0.949 | 0.59% |
| **Ensemble (RF:LGBM:XGB = 1:2:2)** | 0.832 | **0.856** | 0.986 | 0.954 | 0.76% |
| Ensemble incl. MLP (search chose RF:MLP = 3:1) | 0.847 | 0.834 | 0.985 | 0.955 | 0.98% |

The 4-member search scores higher on validation but lower on test. The validation split has only a handful of flows of the rarest classes, so selecting among many weight vectors and biases overfits it. We deploy the 3-tree ensemble; see the paper for this caveat.

**Final (leaderboard) model.** `models/best.joblib` uses the same recipe retrained on train+test
(`python main.py train --model {rf,lgbm,xgb} --full --tag final_…`, then
`train --model ensemble --full --members final_rf final_lgbm final_xgb`). Its weights came out as
RF:LGBM:XGB = 1:3:2. Having seen the test split, it has no held-out score of its own. The 0.856 above
is its estimate. Training on more data helps most for the rare classes: validation macro-F1 of
LightGBM went from 0.799 to 0.828.

Weakest classes for the ensemble (test F1):
* FTP-BruteForce 0.55 and DoS-SlowHTTPTest 0.88. These two share >99.99% of their feature vectors.
* Infilteration 0.31. 28.5% of its flows are identical to Benign flows.
* The web attacks: SQL Injection 0.65, Brute Force -Web 0.70 and Brute Force -XSS 0.88. They have only 87–611 flows in total.

Per-class tables: `python paper/make_tables.py`. Figures: `reports/figures/cm_*.png`, `roc_*.png`.
Every run is logged in `reports/experiments.jsonl`.

## Repository layout
```
main.py               CLI entry point
requirements.txt      pinned dependencies
src/nids/             config, download, preprocess, dataset, features, eda, models, train, evaluate, bundle
app/dashboard.py      Streamlit dashboard  (app/sample_flows.csv: labelled demo traffic)
tests/                pytest unit tests (no data needed)
reports/              metrics, experiment log, figures
models/               best.joblib = the final deployed bundle (other bundles are produced by main.py)
```
