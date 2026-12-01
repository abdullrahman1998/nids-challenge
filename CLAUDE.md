# CLAUDE.md — NIDS Challenge (CSE-CIC-IDS2018)

Communicate with the user in Arabic (Gulf dialect). Code, comments, README, and paper are in English.

## Project
University competition: multi-class network intrusion detection on CSE-CIC-IDS2018
(15 labels, verbatim spellings incl. `Infilteration`). Ranked on a **hidden test set by macro F1**.
Graded: data pipeline, methodology, reproducibility (TA clones & runs), Streamlit/Flask dashboard,
4-page IEEE paper (confusion matrix, ROC, F1), presentation, leaderboard rank.
Required in repo: `main.py`, `requirements.txt`, `README.md`. Code clean & modular.
**Citations must be real and must support the sentence.** Never invent references.

## Machine constraints
Windows 11, 7.6 GB RAM, 12 logical cores, no GPU, ~140 GB free on C:.
→ Always read CSVs in chunks, downcast to float32, subsample Benign. Never load a full day at once.

## Layout
- `src/nids/config.py` — paths, file list, labels, drop columns
- `src/nids/download.py` — resumable S3 download (re-run to resume)
- `data/raw/` — the 10 day CSVs (gitignored). `data/processed/` — parquet outputs (gitignored)
- `models/` — trained artifacts (gitignored), `reports/` — metrics & figures
- `app/` — Streamlit dashboard
- venv: `.venv/` (Python 3.12). Run with `.venv/Scripts/python`

## Status / progress log
- [x] Project scaffolding, git init, venv, config, downloader
- [x] Download all 10 days → `data/raw/` (7 GB)
- [x] Phase 1: cleaning → `data/processed/*.parquet`; `train.parquet` (2.1M unique rows w/ weights) + `test.parquet` (1.8M); EDA in `reports/`
- [~] Phase 2 test macro-F1: rf 0.8377, lgbm 0.8361, mlp 0.6993 (MLP unstable: val F1 oscillates, lr too high). xgb NOT trained yet (run killed by OS memory reaper at start). Next: xgb, lgbm retune, ensemble rf+lgbm, promote best → `models/best.joblib`
- RAM is the bottleneck: run ONE training process at a time; the OS reaper killed a run at ~0 MB free. User authorised closing non-essential apps to protect training (never kill system processes / unsaved editors).
- [x] Phase 3: Streamlit dashboard written (`app/dashboard.py`, sample `app/sample_flows.csv`) — needs a trained `best.joblib` to run
- [x] main.py CLI, README (results section pending), tests (9 passing: `pytest -q`)
- [ ] Final retrain on train+test for leaderboard submission (optional, decide after ablation)
- [ ] Paper (IEEE, 4 pages) — verify every citation with web search before using it

## Notes / decisions
- Thuesday-20-02 file (4 GB) has extra identifier columns (Flow ID, Src/Dst IP, Src Port) → dropped.
- Data parsing via pyarrow (16x faster than pandas). Windows: open text files with encoding="utf-8".
- Split train/test by feature-vector hash (no duplicate leakage); val split also by hash (group split).
- Train rows deduplicated with multiplicity weights `_w`; test keeps all attacks + 50% Benign (`_w`=2).
- Class weights tempered: w = _w * W_c^-alpha (alpha tuned). Per-class log-prob biases tuned on val for macro-F1.
- FTP-BruteForce ≡ DoS-SlowHTTPTest (99.99% identical vectors, 57 vectors total; per-vector label ratio varies → best achievable F1 sum ≈ 1.41).
- 28.5% of Infilteration flows share feature vectors with Benign → inherent ceiling.
- Web attacks are tiny (611/230/87 flows total).
- Git identity set repo-locally (user.name abdullrahman1998).
