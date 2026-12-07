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
- [x] Phase 2 test macro-F1: ensemble(rf,lgbm,xgb 1:2:2) 0.856 > xgb 0.849 > rf 0.838 > lgbm 0.836 > mlp 0.784 (after stabilising). Ensemble incl. MLP: val 0.847 but test 0.834 (val overfit, disclosed in paper). Ablation (lgbm): alpha no consistent effect after bias tuning; SMOTE val↑ but test 0.817 (FTP→0) → not used.
- [x] FINAL model `models/best.joblib` = final_ensemble (rf,lgbm,xgb retrained with `--full` on train+test, weights 1:3:2). metrics_best.json = held-out metrics of `ensemble`, with a note.
- Long runs: launch DETACHED via `Start-Process powershell -File chain.ps1` (Claude Code's memory reaper kills its own background shells). Use `cmd /c ... > log 2>&1` for UTF-8 logs (PowerShell `*>` writes UTF-16).
- Bash tool collapses `\\` in heredocs → write scripts with the Write tool when they contain backslashes (LaTeX!).
- [x] Phase 3: Streamlit dashboard redesigned (threat level, severity donut, timeline, attack cards+playbook, model comparison); headless-tested with AppTest.
- [x] main.py CLI, README results, tests (10 passing: `pytest -q`)
- [x] Paper filled; authors = Abdulrahman Abdulla Almarri & Ali Rashid Alnaimi, Joaan Bin Jassim Academy for Defence Studies. Compiled on Overleaf = exactly 4 pages (PDF in Downloads). Pending: user fixes ref [8] typo Naryanaswamy->Narayanaswamy in Overleaf (already fixed in repo), adds the GitHub link sentence (added in repo 2026-12-07, end of Sec. dashboard paragraph), checks still 4 pages, and re-downloads PDF.
- [x] GitHub: https://github.com/abdullrahman1998/nids-challenge (public, master). gh at C:\Program Files\GitHub CLI\gh.exe (not on PATH).
- [x] Live demo: https://super-intrusion-detector.streamlit.app/ (Streamlit Cloud, entry app/dashboard.py, app/requirements.txt). Auto-redeploys on push. Keep-awake GitHub Action every 6 h (.github/workflows/keep-awake.yml); wake-click path not yet observed.
- [x] Dashboard: renamed Super Intrusion Detector, About (team, supervisor Dr. Mouatez Karbab), scope note, How-it-works, feature-importance chart, Attack guide tab, footer.
- [x] Slides (EN + AR, 17 slides, two-part Arabic speaker notes) in Desktop\الماجستير\الفصل الثالث(خريف2026)\د.معتز\. Generators were in a temp scratchpad (now gone).
- [ ] Remaining (user): record 10-min video; submit. Unknown: deadline, how leaderboard predictions are submitted.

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
