"""SOC Threat Detection Dashboard (Streamlit).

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
SEV_ORDER = ["Critical", "High", "Medium", "None"]
SEV_COLOR = {"Critical": "#d62728", "High": "#ff7f0e", "Medium": "#e6c229", "None": "#2ca02c"}
SHOW_COLS = ["Dst Port", "Protocol", "Timestamp", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts",
             "TotLen Fwd Pkts", "Flow Byts/s", "Flow Pkts/s"]

st.set_page_config(page_title="NIDS Threat Dashboard", page_icon="🛡️", layout="wide")


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading model...")
def load_bundle(path: str) -> NIDSBundle:
    return NIDSBundle.load(path)


@st.cache_data(show_spinner=False)
def read_csv(data: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(data), dtype=str, low_memory=False)
    return drop_header_rows(df.rename(columns=lambda c: str(c).strip())).reset_index(drop=True)


def available_models() -> list[Path]:
    paths = sorted(p for p in MODELS_DIR.glob("*.joblib") if not p.name.startswith("dev_"))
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


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛡️ NIDS Threat Dashboard")
st.sidebar.caption("CSE-CIC-IDS2018 · multi-class flow classifier")
models = available_models()
if not models:
    st.error("No trained model found in `models/`. Run `python main.py train --model lgbm --promote` first.")
    st.stop()
model_path = st.sidebar.selectbox("Model", models, format_func=lambda p: p.stem)
bundle = load_bundle(str(model_path))
meta = bundle.meta
st.sidebar.markdown(
    f"**Type:** `{meta.get('kind', '?')}`  \n"
    f"**Features:** {len(bundle.pipeline.selected_)}  \n"
    f"**Validation macro-F1:** {meta.get('val_macro_f1', float('nan')):.4f}")
min_score = st.sidebar.slider("Minimum threat score to list a flow", 0.0, 1.0, 0.5, 0.01,
                              help="Threat score = 1 − P(Benign). Flows predicted as attacks are always listed "
                                   "when their score is at least this value.")

# ------------------------------------------------------------------ input
st.title("Network Threat Report")
tab_report, tab_model = st.tabs(["📄 Threat report", "📊 Model card"])

with tab_report:
    c1, c2 = st.columns([3, 1])
    up = c1.file_uploader("Upload network traffic (CICFlowMeter CSV)", type=["csv"])
    use_sample = c2.button("Use sample traffic", disabled=not SAMPLE_CSV.exists(),
                           help="A labelled sample drawn from the held-out test split")
    if use_sample:
        st.session_state["source"] = ("sample", SAMPLE_CSV.read_bytes())
    if up is not None:
        st.session_state["source"] = (up.name, up.getvalue())

    if "source" not in st.session_state:
        st.info("Upload a CSV exported by CICFlowMeter (same columns as CSE-CIC-IDS2018) to generate a threat report.")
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

    # ---- KPIs
    k = st.columns(5)
    k[0].metric("Flows analysed", f"{len(rep):,}")
    k[1].metric("Malicious flows", f"{n_mal:,}", f"{n_mal / max(len(rep), 1):.2%} of traffic", delta_color="inverse")
    k[2].metric("Attack types", int(rep.loc[malicious, "Predicted"].nunique()))
    k[3].metric("Critical alerts", int((rep["Severity"] == "Critical").sum()))
    k[4].metric("Throughput", f"{len(rep) / max(elapsed, 1e-6):,.0f} flows/s")

    if n_mal == 0:
        st.success(f"✅ No malicious flows detected in **{name}**.")
    else:
        top = rep.loc[malicious, "Predicted"].value_counts()
        st.error(f"🚨 **{n_mal:,} malicious flows** detected in **{name}** — dominant threat: "
                 f"**{top.index[0]}** ({top.iloc[0]:,} flows).")

    # ---- charts
    g1, g2 = st.columns(2)
    counts = rep["Predicted"].value_counts().reset_index()
    counts.columns = ["Class", "Flows"]
    counts["Severity"] = counts["Class"].map(lambda c: SEVERITY.get(c, "High"))
    fig = px.bar(counts, x="Flows", y="Class", color="Severity", orientation="h", log_x=True,
                 color_discrete_map=SEV_COLOR, category_orders={"Severity": SEV_ORDER},
                 title="Flows per predicted class (log scale)")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420)
    g1.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(rep, x="Threat Score", nbins=50, log_y=True, color="Severity",
                       color_discrete_map=SEV_COLOR, category_orders={"Severity": SEV_ORDER},
                       title="Threat score distribution (log count)")
    fig.update_layout(height=420)
    g2.plotly_chart(fig, use_container_width=True)

    if "Dst Port" in rep.columns and n_mal:
        ports = (rep[malicious].groupby(["Dst Port", "Predicted"]).size().reset_index(name="Flows")
                 .sort_values("Flows", ascending=False).head(20))
        fig = px.bar(ports, x="Dst Port", y="Flows", color="Predicted", title="Most targeted destination ports")
        fig.update_xaxes(type="category")
        st.plotly_chart(fig, use_container_width=True)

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
                 use_container_width=True, height=420, hide_index=True)
    st.download_button("⬇️ Download full threat report (CSV)", rep.to_csv(index=False).encode(),
                       file_name=f"threat_report_{Path(name).stem}.csv", mime="text/csv")

    # ---- ground-truth evaluation when labels are present
    if has_truth:
        from sklearn.metrics import confusion_matrix, f1_score
        st.subheader("Evaluation against provided labels")
        y = rep["True Label"].to_numpy()
        labs = [c for c in bundle.classes if c in set(y) | set(pred)]
        e = st.columns(3)
        e[0].metric("Macro F1", f"{f1_score(y, pred, labels=[c for c in labs if c in set(y)], average='macro', zero_division=0):.4f}")
        e[1].metric("Accuracy", f"{(y == pred).mean():.4f}")
        att, patt = y != BENIGN, pred != BENIGN
        e[2].metric("Attack detection rate", f"{(att & patt).sum() / max(att.sum(), 1):.4f}")
        cm = confusion_matrix(y, pred, labels=labs)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig = go.Figure(go.Heatmap(z=cmn, x=labs, y=labs, colorscale="Blues", zmin=0, zmax=1,
                                   text=cm, texttemplate="%{text}", hovertemplate="true %{y}<br>pred %{x}<br>%{z:.3f}<extra></extra>"))
        fig.update_layout(title="Confusion matrix (row-normalised colour, counts as text)",
                          xaxis_title="Predicted", yaxis_title="True", height=600, yaxis_autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

with tab_model:
    st.subheader(f"Model: {model_path.stem}")
    st.json({k: v for k, v in meta.items() if k != "features"}, expanded=False)
    mfile = REPORTS_DIR / f"metrics_{model_path.stem}.json"
    if mfile.exists():
        m = json.loads(mfile.read_text())
        c = st.columns(4)
        c[0].metric("Test macro-F1", f"{m['macro_f1']:.4f}")
        c[1].metric("Test accuracy", f"{m['accuracy']:.4f}")
        c[2].metric("Detection rate", f"{m['binary']['detection_rate']:.4f}")
        c[3].metric("False-positive rate", f"{m['binary']['false_positive_rate']:.5f}")
        st.dataframe(pd.DataFrame(m["per_class"]).T.style.format(
            {"precision": "{:.4f}", "recall": "{:.4f}", "f1": "{:.4f}", "support": "{:,.0f}"}),
            use_container_width=True)
    figs = REPORTS_DIR / "figures"
    for fname, cap in [(f"cm_{model_path.stem}.png", "Confusion matrix (test split)"),
                       (f"roc_{model_path.stem}.png", "ROC curves (test split)"),
                       ("mutual_information.png", "Feature relevance (mutual information)"),
                       ("class_distribution.png", "Class distribution")]:
        if (figs / fname).exists():
            st.image(str(figs / fname), caption=cap)
    st.markdown("**Selected features:** " + ", ".join(f"`{f}`" for f in bundle.pipeline.selected_))
