"""Super Intrusion Detector - network threat dashboard (Streamlit).

Run:  python main.py dashboard     (or: streamlit run app/dashboard.py)

Upload a CICFlowMeter CSV -> the pre-trained bundle classifies every flow ->
a Threat Report highlights malicious flows, attack types, severities and,
if the file is labelled, live evaluation metrics.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nids.bundle import NIDSBundle  # noqa: E402
from nids.config import BENIGN, LABEL_COL, MODELS_DIR, REPORTS_DIR  # noqa: E402
from nids.preprocess import drop_header_rows  # noqa: E402

SAMPLE_CSV = ROOT / "app" / "sample_flows.csv"

SEVERITY = {
    "DDoS attacks-LOIC-HTTP": "Critical", "DDOS attack-HOIC": "Critical", "DDOS attack-LOIC-UDP": "Critical",
    "DoS attacks-Hulk": "High", "DoS attacks-GoldenEye": "High", "DoS attacks-Slowloris": "High",
    "DoS attacks-SlowHTTPTest": "High", "SQL Injection": "Critical", "Infilteration": "Critical",
    "Bot": "Critical", "Brute Force -Web": "High", "Brute Force -XSS": "High",
    "FTP-BruteForce": "Medium", "SSH-Bruteforce": "Medium", BENIGN: "None",
}
# Short analyst notes shown in the threat report (general descriptions of each attack family).
PLAYBOOK = {
    "DDoS attacks-LOIC-HTTP": ("HTTP flood from many hosts (LOIC).", "Rate-limit / block sources at the edge, enable DDoS protection."),
    "DDOS attack-HOIC": ("High-volume HTTP flood (HOIC).", "Rate-limit / block sources at the edge, enable DDoS protection."),
    "DDOS attack-LOIC-UDP": ("UDP flood from many hosts (LOIC).", "Filter UDP to the target, contact upstream provider."),
    "DoS attacks-Hulk": ("HTTP flood with randomised requests (HULK).", "Rate-limit per source, enable WAF challenge."),
    "DoS attacks-GoldenEye": ("HTTP keep-alive flood (GoldenEye).", "Limit connections per client, tune keep-alive timeouts."),
    "DoS attacks-Slowloris": ("Slow partial HTTP headers that exhaust connections.", "Lower header timeouts, use a reverse proxy."),
    "DoS attacks-SlowHTTPTest": ("Slow HTTP body / read attack.", "Lower request timeouts, limit connections per IP."),
    "SQL Injection": ("Malicious SQL in web requests.", "Inspect web logs, patch input validation, enable WAF rules."),
    "Infilteration": ("Internal host compromised and used for scanning / exfiltration.", "Isolate the host, run forensics."),
    "Bot": ("Botnet command-and-control traffic.", "Isolate infected hosts, block C2 destinations."),
    "Brute Force -Web": ("Password guessing against a web login.", "Lock out / throttle accounts, enforce MFA."),
    "Brute Force -XSS": ("Cross-site-scripting payloads in web requests.", "Sanitise output, enable WAF XSS rules."),
    "FTP-BruteForce": ("Password guessing against FTP.", "Disable FTP or restrict by IP, throttle logins."),
    "SSH-Bruteforce": ("Password guessing against SSH.", "Key-only auth, fail2ban, restrict SSH by IP."),
}
SEV_ORDER = ["Critical", "High", "Medium", "None"]
SEV_COLOR = {"Critical": "#e5484d", "High": "#f76b15", "Medium": "#f5c518", "None": "#30a46c"}
SHOW_COLS = ["Dst Port", "Protocol", "Timestamp", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts",
             "TotLen Fwd Pkts", "Flow Byts/s", "Flow Pkts/s"]
FRIENDLY = {"best": "★ Final model (deployed)", "ensemble": "Ensemble (RF + LightGBM + XGBoost)",
            "final_ensemble": "Final ensemble (trained on train+test)", "final_rf": "Final RF (train+test)",
            "final_lgbm": "Final LightGBM (train+test)", "final_xgb": "Final XGBoost (train+test)",
            "ensemble4": "Ensemble incl. MLP", "rf": "Random Forest", "xgb": "XGBoost",
            "lgbm": "LightGBM", "mlp": "MLP (neural network)"}
COMPARED = ["ensemble", "xgb", "rf", "lgbm", "ensemble4", "mlp"]  # models shown in the comparison table

st.set_page_config(page_title="Super Intrusion Detector", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.hero {background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 60%, #0e7490 100%);
       border-radius: 14px; padding: 22px 28px; color: #f8fafc; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 1.9rem; color: #f8fafc;}
.hero p {margin: 4px 0 0; opacity: .85;}
div[data-testid="stMetric"] {background: rgba(148,163,184,.10); border: 1px solid rgba(148,163,184,.25);
       border-radius: 12px; padding: 12px 16px;}
.badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem; font-weight:600; color:#fff;}
.card {border:1px solid rgba(148,163,184,.30); border-radius:12px; padding:12px 16px; margin-bottom:10px;}
.card h4 {margin:0 0 4px; font-size:1rem;}
.card small {opacity:.8;}
.flow {display:flex; flex-wrap:wrap; align-items:stretch; gap:6px; margin:4px 0 14px;}
.step {flex:1 1 120px; border:1px solid rgba(148,163,184,.35); border-radius:12px; padding:10px 12px;
       background:rgba(14,116,144,.08);}
.step b {display:block; font-size:.92rem; margin-bottom:2px;}
.step span {font-size:.78rem; opacity:.8;}
.arrow {align-self:center; font-size:1.2rem; opacity:.6;}
.footer {margin-top:36px; padding-top:12px; border-top:1px solid rgba(148,163,184,.3);
         text-align:center; font-size:.8rem; opacity:.75;}
</style>""", unsafe_allow_html=True)


def badge(sev: str) -> str:
    return f'<span class="badge" style="background:{SEV_COLOR[sev]}">{sev}</span>'


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading model...")
def load_bundle(path: str) -> NIDSBundle:
    return NIDSBundle.load(path)


@st.cache_data(show_spinner=False)
def read_csv(data: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(data), dtype=str, low_memory=False)
    return drop_header_rows(df.rename(columns=lambda c: str(c).strip())).reset_index(drop=True)


def available_models() -> list[Path]:
    paths = sorted(p for p in MODELS_DIR.glob("*.joblib")
                   if not p.name.startswith(("dev_", "abl_")))
    best = MODELS_DIR / "best.joblib"
    return ([best] if best in paths else []) + [p for p in paths if p != best]


def run_inference(bundle: NIDSBundle, df: pd.DataFrame, batch: int = 50_000):
    bar = st.progress(0.0, text="Classifying flows...")
    labels, probas = [], []
    for i in range(0, len(df), batch):
        lab, pr = bundle.predict(df.iloc[i:i + batch])
        labels.append(lab); probas.append(pr)
        bar.progress(min(1.0, (i + batch) / len(df)), text=f"Classified {min(i + batch, len(df)):,} / {len(df):,} flows")
    bar.empty()
    return np.concatenate(labels), np.vstack(probas)


@st.cache_data(show_spinner=False)
def feature_importance(path: str) -> pd.DataFrame:
    """Normalised feature importances, averaged over ensemble members by their weights."""
    b = load_bundle(path)
    members = getattr(b.model, "members", [b.model])
    weights = getattr(b.model, "weights", [1.0] * len(members))
    total = np.zeros(len(b.pipeline.selected_))
    for m, w in zip(members, weights):
        est = getattr(m, "model", m)
        imp = np.asarray(getattr(est, "feature_importances_", np.zeros_like(total)), dtype=float)
        if imp.sum() > 0:
            total += w * imp / imp.sum()
    df = pd.DataFrame({"Feature": list(b.pipeline.selected_), "Importance": total})
    return df[df["Importance"] > 0].sort_values("Importance", ascending=False)


def load_metrics(stem: str) -> dict | None:
    f = REPORTS_DIR / f"metrics_{stem}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛡️ Super Intrusion Detector")
st.sidebar.caption("CSE-CIC-IDS2018 · 15-class flow classifier")
models = available_models()
if not models:
    st.error("No trained model found in `models/`. Run `python main.py train --model lgbm --promote` first.")
    st.stop()
model_path = st.sidebar.selectbox("Model", models, format_func=lambda p: FRIENDLY.get(p.stem, p.stem))
bundle = load_bundle(str(model_path))
meta = bundle.meta
test_m = load_metrics(model_path.stem)
st.sidebar.markdown(
    f"**Type:** `{meta.get('kind', '?')}`"
    + (f" ({', '.join(f'{m}×{w}' for m, w in zip(meta['members'], meta['weights']) if w)})"
       if meta.get("kind") == "ensemble" else "")
    + f"  \n**Features:** {len(bundle.pipeline.selected_)}"
    + (f"  \n**Test macro-F1:** {test_m['macro_f1']:.4f}" if test_m else ""))
min_score = st.sidebar.slider("Minimum threat score to list a flow", 0.0, 1.0, 0.5, 0.01,
                              help="Threat score = 1 − P(Benign). Flows predicted as attacks are listed "
                                   "when their score is at least this value.")
with st.sidebar.expander("About"):
    st.markdown("**Team:** Abdulrahman Abdulla Almarri · Ali Rashid Alnaimi  \n"
                "**Supervisor:** Dr. Mouatez Karbab  \n"
                "**Joaan Bin Jassim Academy for Defence Studies**, Doha, Qatar")
    st.markdown("Each network flow (CICFlowMeter features) is classified into Benign or one of 14 attack "
                "types. Decision biases are tuned for macro-F1.  \n"
                "[Source code on GitHub](https://github.com/abdullrahman1998/nids-challenge)")

# ------------------------------------------------------------------ header + input
st.markdown('<div class="hero"><h1>🛡️ Super Intrusion Detector</h1>'
            '<p>Machine-learning network intrusion detection on CSE-CIC-IDS2018 · '
            'Upload CICFlowMeter traffic → every flow is classified → threats ranked by severity</p></div>',
            unsafe_allow_html=True)
st.caption("ℹ️ This system **detects and reports** attacks in recorded traffic (offline analysis). "
           "It does not block traffic in real time; in production it would feed alerts to a SOC / firewall.")

STEPS = [("📥 Upload", "CICFlowMeter CSV, one row per network flow"),
         ("🧹 Clean", "drop IDs, fix ±∞ / missing values, float32"),
         ("🎯 Select features", "49 informative flow features"),
         ("🌲 3 models", "Random Forest · LightGBM · XGBoost"),
         ("🗳️ Vote", "weighted soft-voting + macro-F1 decision biases"),
         ("📄 Report", "Benign or 1 of 14 attacks, ranked by severity")]
with st.expander("⚙️ How it works", expanded=False):
    st.markdown('<div class="flow">' + '<div class="arrow">→</div>'.join(
        f'<div class="step"><b>{t}</b><span>{d}</span></div>' for t, d in STEPS) + "</div>",
        unsafe_allow_html=True)
    st.caption("Trained on CSE-CIC-IDS2018 (16.2 M flows). Test macro-F1 0.856 · detection rate 95.4% · "
               "false-positive rate 0.76% on a leakage-safe held-out split.")
tab_report, tab_model, tab_guide = st.tabs(["📄 Threat report", "📊 Model card", "🧭 Attack guide"])

with tab_model:
    st.subheader(f"Model: {FRIENDLY.get(model_path.stem, model_path.stem)}")
    if test_m:
        if test_m.get("note"):
            st.info(test_m["note"])
        c = st.columns(4)
        c[0].metric("Test macro-F1", f"{test_m['macro_f1']:.4f}")
        c[1].metric("Test accuracy", f"{test_m['accuracy']:.4f}")
        c[2].metric("Detection rate", f"{test_m['binary']['detection_rate']:.4f}")
        c[3].metric("False-positive rate", f"{test_m['binary']['false_positive_rate']:.5f}")
        pc = pd.DataFrame(test_m["per_class"]).T
        fig = px.bar(pc.reset_index(), x="f1", y="index", orientation="h", range_x=[0, 1],
                     color="f1", color_continuous_scale="RdYlGn", range_color=[0, 1],
                     title="Per-class F1 on the held-out test split")
        fig.update_layout(yaxis={"categoryorder": "total ascending", "title": None}, height=480,
                          coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pc.style.format(
            {"precision": "{:.4f}", "recall": "{:.4f}", "f1": "{:.4f}", "support": "{:,.0f}"}),
            width="stretch")
    # comparison of all evaluated models (from the saved metrics, so it also works when only
    # the deployed bundle is present, e.g. on Streamlit Cloud)
    rows = []
    for stem in COMPARED:
        m = load_metrics(stem)
        if m:
            rows.append({"Model": FRIENDLY.get(stem, stem), "Macro-F1": m["macro_f1"],
                         "Detection rate": m["binary"]["detection_rate"],
                         "False-positive rate": m["binary"]["false_positive_rate"]})
    if rows:
        st.markdown("**All evaluated models (held-out test split)**")
        st.dataframe(pd.DataFrame(rows).sort_values("Macro-F1", ascending=False).style.format(
            {"Macro-F1": "{:.4f}", "Detection rate": "{:.4f}", "False-positive rate": "{:.5f}"}),
            width="stretch", hide_index=True)
    fi = feature_importance(str(model_path)).head(15)
    if len(fi):
        fig = px.bar(fi, x="Importance", y="Feature", orientation="h",
                     title="Top-15 features the model relies on (importance, averaged over ensemble members)")
        fig.update_traces(marker_color="#0e7490")
        fig.update_layout(yaxis={"categoryorder": "total ascending", "title": None}, height=460,
                          xaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption("Higher = the trees split on this feature more often / with more gain. The minimum forward segment size, "
                   "inter-arrival times, the initial TCP window and the destination port matter most.")
    figs = REPORTS_DIR / "figures"
    i1, i2 = st.columns(2)
    for col, (fname, cap) in zip([i1, i2, i1, i2],
                                 [(f"cm_{model_path.stem}.png", "Confusion matrix (test split)"),
                                  (f"roc_{model_path.stem}.png", "ROC curves (test split)"),
                                  ("mutual_information.png", "Feature relevance (mutual information)"),
                                  ("class_distribution.png", "Class distribution")]):
        if (figs / fname).exists():
            col.image(str(figs / fname), caption=cap)
    with st.expander("Model metadata and selected features"):
        st.json({k: v for k, v in meta.items() if k != "features"}, expanded=False)
        st.markdown(", ".join(f"`{f}`" for f in bundle.pipeline.selected_))

with tab_guide:
    st.subheader("The 14 attack types the model detects")
    st.caption("What each attack is, how severe it is, the recommended response, and how well the "
               "model detects it (F1 on the held-out test split).")
    pcf = (load_metrics("best") or {}).get("per_class", {})
    guide = pd.DataFrame([{"Attack": a, "Severity": SEVERITY[a], "What it is": d, "Recommended response": r,
                           "Model F1": pcf.get(a, {}).get("f1")} for a, (d, r) in PLAYBOOK.items()])
    guide["_o"] = guide["Severity"].map(SEV_ORDER.index)
    guide = guide.sort_values(["_o", "Attack"]).drop(columns="_o")
    st.dataframe(guide, hide_index=True, width="stretch",
                 column_config={"Model F1": st.column_config.ProgressColumn(
                     "Model F1", min_value=0.0, max_value=1.0, format="%.3f")})

st.markdown('<div class="footer">Super Intrusion Detector · Abdulrahman Abdulla Almarri &amp; Ali Rashid Alnaimi · '
            'Joaan Bin Jassim Academy for Defence Studies · Supervisor: Dr. Mouatez Karbab · 2026</div>',
            unsafe_allow_html=True)

with tab_report:
    c1, c2 = st.columns([3, 1])
    up = c1.file_uploader("Upload network traffic (CICFlowMeter CSV)", type=["csv"])
    c2.write(""); c2.write("")
    use_sample = c2.button("▶ Use sample traffic", disabled=not SAMPLE_CSV.exists(), width="stretch",
                           help="A labelled sample drawn from the held-out test split")
    if use_sample:
        st.session_state["source"] = ("sample_flows.csv", SAMPLE_CSV.read_bytes())
    if up is not None:
        st.session_state["source"] = (up.name, up.getvalue())

    if "source" not in st.session_state:
        st.info("Upload a CSV exported by CICFlowMeter (same columns as CSE-CIC-IDS2018), "
                "or click **Use sample traffic** to try the dashboard.")
        st.stop()

    name, data = st.session_state["source"]
    df = read_csv(data)
    t0 = time.time()
    try:
        pred, proba = run_inference(bundle, df)
    except KeyError as e:
        st.error(f"The file does not look like CICFlowMeter output: {e}")
        st.stop()
    elapsed = time.time() - t0
    score = bundle.threat_score(proba)
    conf = proba.max(axis=1)
    rep = pd.DataFrame({"Flow #": np.arange(1, len(df) + 1), "Predicted": pred,
                        "Severity": [SEVERITY.get(p, "High") for p in pred],
                        "Threat Score": score.round(4), "Confidence": conf.round(4)})
    for c in SHOW_COLS:
        if c in df.columns:
            rep[c] = df[c].values
    has_truth = LABEL_COL in df.columns
    if has_truth:
        rep["True Label"] = df[LABEL_COL].astype(str).str.strip().values

    malicious = rep["Predicted"] != BENIGN
    n_mal = int(malicious.sum())
    sev_counts = rep.loc[malicious, "Severity"].value_counts()

    # ---- overall threat level
    if n_mal == 0:
        level = "None"
    elif sev_counts.get("Critical", 0):
        level = "Critical"
    elif sev_counts.get("High", 0):
        level = "High"
    else:
        level = "Medium"

    # ---- KPIs
    k = st.columns(5)
    k[0].metric("Flows analysed", f"{len(rep):,}")
    k[1].metric("Malicious flows", f"{n_mal:,}", f"{n_mal / max(len(rep), 1):.2%} of traffic", delta_color="inverse")
    k[2].metric("Attack types", int(rep.loc[malicious, "Predicted"].nunique()))
    k[3].metric("Critical alerts", int(sev_counts.get("Critical", 0)))
    k[4].metric("Throughput", f"{len(rep) / max(elapsed, 1e-6):,.0f} flows/s")

    if n_mal == 0:
        st.success(f"✅ No malicious flows detected in **{name}**.")
    else:
        top = rep.loc[malicious, "Predicted"].value_counts()
        st.markdown(f"#### Overall threat level: {badge(level)}", unsafe_allow_html=True)
        st.error(f"🚨 **{n_mal:,} malicious flows** detected in **{name}** — dominant threat: "
                 f"**{top.index[0]}** ({top.iloc[0]:,} flows).")

    # ---- charts
    g1, g2 = st.columns([3, 2])
    counts = rep["Predicted"].value_counts().reset_index()
    counts.columns = ["Class", "Flows"]
    counts["Severity"] = counts["Class"].map(lambda c: SEVERITY.get(c, "High"))
    fig = px.bar(counts, x="Flows", y="Class", color="Severity", orientation="h", log_x=True,
                 color_discrete_map=SEV_COLOR, category_orders={"Severity": SEV_ORDER},
                 title="Flows per predicted class (log scale)", text="Flows")
    fig.update_layout(yaxis={"categoryorder": "total ascending", "title": None}, height=440,
                      margin=dict(l=10, r=10, t=50, b=10))
    g1.plotly_chart(fig, width="stretch")

    sev_all = rep["Severity"].value_counts().reindex(SEV_ORDER).dropna().reset_index()
    sev_all.columns = ["Severity", "Flows"]
    fig = px.pie(sev_all, names="Severity", values="Flows", hole=.55, color="Severity",
                 color_discrete_map=SEV_COLOR, title="Traffic by severity")
    fig.update_layout(height=440, margin=dict(l=10, r=10, t=50, b=10))
    g2.plotly_chart(fig, width="stretch")

    g3, g4 = st.columns(2)
    fig = px.histogram(rep, x="Threat Score", nbins=50, log_y=True, color="Severity",
                       color_discrete_map=SEV_COLOR, category_orders={"Severity": SEV_ORDER},
                       title="Threat score distribution (log count)")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10))
    g3.plotly_chart(fig, width="stretch")
    if "Dst Port" in rep.columns and n_mal:
        ports = (rep[malicious].groupby(["Dst Port", "Predicted"]).size().reset_index(name="Flows")
                 .sort_values("Flows", ascending=False).head(15))
        fig = px.bar(ports, x="Dst Port", y="Flows", color="Predicted", title="Most targeted destination ports")
        fig.update_xaxes(type="category")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10))
        g4.plotly_chart(fig, width="stretch")

    if "Timestamp" in rep.columns and n_mal:
        ts = pd.to_datetime(rep["Timestamp"], dayfirst=True, errors="coerce")
        if ts.notna().mean() > 0.5 and ts.nunique() > 5:
            tl = rep.assign(_t=ts.dt.floor("min"))[malicious & ts.notna()]
            tl = tl.groupby(["_t", "Predicted"]).size().reset_index(name="Flows")
            fig = px.area(tl, x="_t", y="Flows", color="Predicted", title="Attack timeline (per minute)")
            fig.update_layout(height=320, xaxis_title=None, margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig, width="stretch")

    # ---- per-attack summary cards
    if n_mal:
        st.subheader("Detected threats")
        summ = (rep[malicious].groupby("Predicted")
                .agg(Flows=("Flow #", "size"), Score=("Threat Score", "mean")).reset_index())
        summ["_sev"] = summ["Predicted"].map(lambda c: SEV_ORDER.index(SEVERITY.get(c, "High")))
        summ = summ.sort_values(["_sev", "Flows"], ascending=[True, False])
        cols = st.columns(3)
        for i, r in enumerate(summ.itertuples()):
            what, action = PLAYBOOK.get(r.Predicted, ("", ""))
            sev = SEVERITY.get(r.Predicted, "High")
            cols[i % 3].markdown(
                f'<div class="card" style="border-left:5px solid {SEV_COLOR[sev]}">'
                f'<h4>{r.Predicted} {badge(sev)}</h4>'
                f'<b>{r.Flows:,}</b> flows · mean threat score {r.Score:.2f}<br>'
                f'<small>{what}<br><b>Response:</b> {action}</small></div>', unsafe_allow_html=True)

    # ---- malicious flow table
    st.subheader("Malicious flows")
    alerts = rep[malicious & (rep["Threat Score"] >= min_score)].copy()
    alerts["_sev"] = alerts["Severity"].map({s: i for i, s in enumerate(SEV_ORDER)})
    alerts = alerts.sort_values(["_sev", "Threat Score"], ascending=[True, False]).drop(columns="_sev")
    st.caption(f"{len(alerts):,} flows shown (predicted malicious and threat score ≥ {min_score:.2f}).")

    def _hl(row):
        return [f"background-color: {SEV_COLOR[row['Severity']]}22"] * len(row)

    view = alerts.head(5000)
    st.dataframe(view.style.apply(_hl, axis=1) if len(view) <= 2000 else view,
                 width="stretch", height=420, hide_index=True,
                 column_config={"Threat Score": st.column_config.ProgressColumn(
                     "Threat Score", min_value=0.0, max_value=1.0, format="%.3f")})
    st.download_button("⬇️ Download full threat report (CSV)", rep.to_csv(index=False).encode(),
                       file_name=f"threat_report_{Path(name).stem}.csv", mime="text/csv")

    # ---- ground-truth evaluation when labels are present
    if has_truth:
        from sklearn.metrics import confusion_matrix, f1_score
        st.subheader("Evaluation against provided labels")
        y = rep["True Label"].to_numpy()
        labs = [c for c in bundle.classes if c in set(y) | set(pred)]
        e = st.columns(4)
        att, patt = y != BENIGN, pred != BENIGN
        e[0].metric("Macro F1", f"{f1_score(y, pred, labels=[c for c in labs if c in set(y)], average='macro', zero_division=0):.4f}")
        e[1].metric("Accuracy", f"{(y == pred).mean():.4f}")
        e[2].metric("Attack detection rate", f"{(att & patt).sum() / max(att.sum(), 1):.4f}")
        e[3].metric("False-positive rate", f"{(~att & patt).sum() / max((~att).sum(), 1):.4f}")
        caught, n_att = int((att & patt).sum()), int(att.sum())
        st.markdown(f"**Attacks caught: {caught:,} of {n_att:,} ({caught / max(n_att, 1):.1%})** · "
                    f"missed: {n_att - caught:,} · false alarms: {int((~att & patt).sum()):,} "
                    f"of {int((~att).sum()):,} benign flows")
        cm = confusion_matrix(y, pred, labels=labs)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig = go.Figure(go.Heatmap(z=cmn, x=labs, y=labs, colorscale="Blues", zmin=0, zmax=1,
                                   text=cm, texttemplate="%{text}", hovertemplate="true %{y}<br>pred %{x}<br>%{z:.3f}<extra></extra>"))
        fig.update_layout(title="Confusion matrix (row-normalised colour, counts as text)",
                          xaxis_title="Predicted", yaxis_title="True", height=600, yaxis_autorange="reversed")
        st.plotly_chart(fig, width="stretch")
