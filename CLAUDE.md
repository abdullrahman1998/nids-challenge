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
- [ ] Download all 10 days (log: `data/download.log`)
- [ ] Phase 1: chunked cleaning → parquet, EDA, feature selection, imbalance handling
- [ ] Phase 2: baseline (RF/XGB/LightGBM), advanced (MLP), tuning, evaluation (macro F1)
- [ ] Phase 3: Streamlit dashboard (CSV upload → Threat Report)
- [ ] main.py CLI, README, tests
- [ ] Paper (IEEE, 4 pages)

## Notes / decisions
- Thuesday-20-02 file (4 GB) has extra identifier columns (Flow ID, Src/Dst IP, Src Port) → dropped.
