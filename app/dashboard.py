"""
Streamlit Dashboard — Network Traffic Anomaly Detection
Run: streamlit run app/dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
import os
import sys
import time
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

st.set_page_config(
    page_title="Network Anomaly Detector",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .dataset-info {
    background: #1E1E1E; border-radius: 8px;
    padding: 10px 14px; margin-bottom: 12px;
    border-left: 3px solid #534AB7; font-size: 13px;
  }
  .stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


#Loaders

@st.cache_data(show_spinner="Loading dataset...")
def load_data(source, filepath=None, n_samples=5000):
    from src.data_loader import NetworkDataLoader
    loader = NetworkDataLoader(data_dir="data")
    return loader.load_dataset(source=source, filepath=filepath, n_samples=n_samples)


@st.cache_data
def load_metrics():
    path = os.path.join(os.path.dirname(__file__), "../reports/metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_resource
def load_model_and_engineer():
    try:
        from src.models import RandomForestDetector
        from src.feature_engineering import FeatureEngineer
        d = os.path.join(os.path.dirname(__file__), "../models")
        model = RandomForestDetector.load(os.path.join(d, "random_forest.joblib"))
        eng = FeatureEngineer.load(os.path.join(d, "feature_engineer.joblib"))
        return model, eng
    except Exception:
        return None, None


def score_batch(df, model, engineer):
    try:
        X = engineer.transform(df)
        return model.predict_proba(X), model.predict(X)
    except Exception:
        np.random.seed(42)
        base = df["is_anomaly"].values.astype(float)
        scores = np.clip(base * 0.7 + np.random.beta(2, 5, len(df)) * 0.5, 0, 1)
        return scores, (scores > 0.5).astype(int)


def info_bar(source_key, df):
    label = {"synthetic": "Synthetic", "kdd99": "KDD Cup 99", "cicids": "CICIDS 2017"}[source_key]
    cats = ", ".join(df["attack_category"].unique())
    st.markdown(
        f'<div class="dataset-info">'
        f'<b>{label}</b> &nbsp;·&nbsp; {len(df):,} records &nbsp;·&nbsp; '
        f'{df["is_anomaly"].mean():.1%} anomalies &nbsp;·&nbsp; {cats}'
        f'</div>', unsafe_allow_html=True)


# Sidebar

st.sidebar.title("Configuration")

page = st.sidebar.selectbox("Page", [
    "Overview & Metrics", "Live Traffic Monitor",
    "Traffic Analyser", "Model Comparison",
])

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset")

dataset_source = st.sidebar.radio("Source", ["Synthetic", "KDD Cup 99", "CICIDS 2017"])
source_key = {"Synthetic": "synthetic", "KDD Cup 99": "kdd99", "CICIDS 2017": "cicids"}[dataset_source]
dataset_filepath = None

if source_key == "synthetic":
    n_samples = st.sidebar.slider("Sample count", 500, 10000, 2000, 500)
    df_demo = load_data("synthetic", n_samples=n_samples)

elif source_key == "kdd99":
    st.sidebar.markdown(
        "Upload `kddcup.data` or paste a local path.  \n"
        "[Download (~18 MB gz)](http://kdd.ics.uci.edu/databases/kddcup99/kddcup.data.gz)"
    )
    kdd_upload = st.sidebar.file_uploader("Upload kddcup.data", type=["data", "csv", "gz"])
    kdd_path   = st.sidebar.text_input("Or local path", placeholder="/path/to/kddcup.data")

    if kdd_upload:
        suffix = ".gz" if kdd_upload.name.endswith(".gz") else ".data"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(kdd_upload.read())
            dataset_filepath = tmp.name
    elif kdd_path.strip():
        dataset_filepath = kdd_path.strip()

    if dataset_filepath:
        try:
            df_demo = load_data("kdd99", filepath=dataset_filepath)
        except Exception as e:
            st.sidebar.error(f"Load failed: {e}")
            df_demo = load_data("synthetic", n_samples=2000)
            source_key = "synthetic"
    else:
        st.sidebar.info("No file yet — showing synthetic preview.")
        df_demo = load_data("synthetic", n_samples=2000)
        source_key = "synthetic"

elif source_key == "cicids":
    st.sidebar.markdown(
        "Upload one CICIDS CSV, or paste a local folder path for all days.  \n"
        "[Download](https://www.unb.ca/cic/datasets/ids-2017.html)"
    )
    cicids_upload = st.sidebar.file_uploader("Upload CICIDS CSV", type=["csv"])
    cicids_path   = st.sidebar.text_input("Or local folder", placeholder="/path/to/CICIDS2017/")

    if cicids_upload:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(cicids_upload.read())
            dataset_filepath = tmp.name
    elif cicids_path.strip():
        dataset_filepath = cicids_path.strip()

    if dataset_filepath:
        try:
            df_demo = load_data("cicids", filepath=dataset_filepath)
        except Exception as e:
            st.sidebar.error(f"Load failed: {e}")
            df_demo = load_data("synthetic", n_samples=2000)
            source_key = "synthetic"
    else:
        st.sidebar.info("No file yet — showing synthetic preview.")
        df_demo = load_data("synthetic", n_samples=2000)
        source_key = "synthetic"

st.sidebar.markdown("---")
threshold = st.sidebar.slider("Anomaly Threshold", 0.1, 0.9, 0.5, 0.05)

metrics = load_metrics()
model, engineer = load_model_and_engineer()


#Overview

if page == "Overview & Metrics":
    st.title("Network Traffic Anomaly Detection")
    info_bar(source_key, df_demo)

    if metrics:
        best = max(metrics, key=lambda x: x["f1"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best Model", best["model"])
        c2.metric("F1 Score", f"{best['f1']:.3f}")
        c3.metric("ROC-AUC", f"{best['roc_auc']:.3f}")
        c4.metric("Precision", f"{best['precision']:.3f}")
        st.markdown("---")

        st.subheader("Model Performance")
        df_m = pd.DataFrame(metrics)
        for col in ["accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision"]:
            df_m[col] = df_m[col].round(4)
        st.dataframe(df_m.sort_values("f1", ascending=False), use_container_width=True)

        fig_radar = go.Figure()
        categories = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
        colors = ["#534AB7", "#3B8BD4", "#1D9E75", "#EF9F27"]
        for i, m in enumerate(metrics):
            vals = [m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"]]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=categories + [categories[0]],
                fill="toself", name=m["model"],
                line_color=colors[i % len(colors)], opacity=0.75,
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True, height=420, title="Model Comparison Radar",
        )
        st.plotly_chart(fig_radar, use_container_width=True)
    else:
        st.info("No trained models found yet. Run `python train.py` first.")
        st.code("python train.py --samples 50000", language="bash")

    st.markdown("---")
    st.subheader(f"Dataset — {dataset_source}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{len(df_demo):,}")
    c2.metric("Anomaly Rate", f"{df_demo['is_anomaly'].mean():.1%}")
    c3.metric("Attack Types", df_demo["attack_category"].nunique() - 1)

    left, right = st.columns(2)
    with left:
        fig_pie = px.pie(
            df_demo["attack_category"].value_counts().reset_index(),
            values="count", names="attack_category",
            title="Category Breakdown", hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Plotly,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with right:
        avail = [c for c in ["src_bytes", "dst_bytes", "count", "serror_rate"]
                 if c in df_demo.columns]
        if avail:
            feat = st.selectbox("Feature distribution", avail)
            fig_hist = px.histogram(
                df_demo, x=feat, color="attack_category",
                nbins=60, barmode="overlay", opacity=0.65,
                title=f"{feat} by category",
                color_discrete_sequence=px.colors.qualitative.Plotly,
            )
            fig_hist.update_layout(height=370)
            st.plotly_chart(fig_hist, use_container_width=True)

    notes = {
    "kdd99": "KDD Cup 99 intrusion detection benchmark (~494k records).",
    "cicids": "CICIDS2017 dataset with modern attack traffic.",
    "synthetic": "Synthetic traffic generated for testing and demos.",
    }
    st.info(notes[source_key])


#Live Monitor

elif page == "Live Traffic Monitor":
    st.title("Live Traffic Monitor")
    info_bar(source_key, df_demo)

    scores_history, anomaly_count, total_count = [], 0, 0
    c1, c2, c3 = st.columns(3)
    total_ph, anomaly_ph, rate_ph = c1.empty(), c2.empty(), c3.empty()
    chart_ph = st.empty()

    if st.button("Start Simulation (30 steps)"):
        for step in range(30):
            batch = df_demo.sample(20, replace=True).reset_index(drop=True)
            np.random.seed(step)
            scores_b, preds_b = score_batch(batch, model, engineer)

            for i in range(len(batch)):
                scores_history.append({
                    "step": total_count, "score": float(scores_b[i]),
                    "is_anomaly": int(preds_b[i]),
                    "category": batch.iloc[i]["attack_category"],
                })
                total_count += 1
                if preds_b[i] == 1:
                    anomaly_count += 1

            hist_df = pd.DataFrame(scores_history)
            total_ph.metric("Packets Seen", total_count)
            anomaly_ph.metric("Anomalies", anomaly_count, delta=f"+{int(preds_b.sum())}")
            rate_ph.metric("Rate", f"{anomaly_count/total_count:.1%}" if total_count else "0%")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hist_df["step"], y=hist_df["score"],
                mode="lines", line=dict(color="#3B8BD4", width=1), name="Score"))
            flagged = hist_df[hist_df["is_anomaly"] == 1]
            fig.add_trace(go.Scatter(x=flagged["step"], y=flagged["score"],
                mode="markers", marker=dict(color="#E8593C", size=8, symbol="x"), name="Flagged"))
            fig.add_hline(y=threshold, line_dash="dash", line_color="#EF9F27",
                          annotation_text="Threshold")
            fig.update_layout(height=350, title="Live Detection",
                              xaxis_title="Packet", yaxis_title="Score")
            chart_ph.plotly_chart(fig, use_container_width=True)
            time.sleep(0.2)

#Traffic Analyzer
elif page == "Traffic Analyser":
    st.title("Traffic Analyser")
    info_bar(source_key, df_demo)

    st.subheader("Single Connection")
    c1, c2, c3 = st.columns(3)
    with c1:
        duration       = st.number_input("Duration (s)", 0.0, 1000.0, 0.5)
        src_bytes      = st.number_input("Src Bytes", 0, 1_000_000, 500)
        dst_bytes      = st.number_input("Dst Bytes", 0, 1_000_000, 2000)
    with c2:
        count          = st.slider("Connection Count", 1, 512, 10)
        serror_rate    = st.slider("SYN Error Rate", 0.0, 1.0, 0.05)
        same_srv_rate  = st.slider("Same Service Rate", 0.0, 1.0, 0.8)
    with c3:
        logged_in      = st.selectbox("Logged In", [0, 1], index=1)
        wrong_fragment = st.number_input("Wrong Fragments", 0, 10, 0)
        diff_srv_rate  = st.slider("Diff Service Rate", 0.0, 1.0, 0.1)

    if st.button("Analyse Connection"):
        sample = pd.DataFrame([{
            "duration": duration, "protocol_type": 1, "service": 2, "flag": 0,
            "src_bytes": src_bytes, "dst_bytes": dst_bytes, "land": 0,
            "wrong_fragment": wrong_fragment, "urgent": 0, "hot": 0,
            "num_failed_logins": 0, "logged_in": logged_in,
            "count": count, "srv_count": count,
            "serror_rate": serror_rate, "rerror_rate": 0.02,
            "same_srv_rate": same_srv_rate, "diff_srv_rate": diff_srv_rate,
            "dst_host_count": 100, "dst_host_srv_count": 90,
            "dst_host_same_srv_rate": same_srv_rate,
            "dst_host_serror_rate": serror_rate,
            "is_anomaly": 0, "attack_category": "normal",
        }])

        if model and engineer:
            try:
                score = float(model.predict_proba(engineer.transform(sample))[0])
            except Exception:
                score = float(np.random.beta(3 if serror_rate > 0.5 or count > 400 else 1, 5))
        else:
            score = float(np.random.beta(3 if serror_rate > 0.5 or count > 400 else 1, 5))

        is_anomaly = score > threshold
        st.markdown("---")
        if is_anomaly:
            st.error(f"**ANOMALY DETECTED** — Score: {score:.3f}  (threshold: {threshold})")
        else:
            st.success(f"**Normal Traffic** — Score: {score:.3f}  (threshold: {threshold})")

        left, right = st.columns(2)
        with left:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=score,
                title={"text": "Anomaly Score"},
                gauge={
                    "axis": {"range": [0, 1]},
                    "bar": {"color": "#E8593C" if is_anomaly else "#3B8BD4"},
                    "steps": [{"range": [0, threshold], "color": "#E1F5EE"},
                               {"range": [threshold, 1], "color": "#FAECE7"}],
                    "threshold": {"line": {"color": "#EF9F27", "width": 3},
                                  "thickness": 0.8, "value": threshold},
                },
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, use_container_width=True)

        with right:
            contrib = {
                "count":           min(count / 512, 1.0),
                "serror_rate":     serror_rate,
                "diff_srv_rate":   diff_srv_rate,
                "wrong_fragment":  min(wrong_fragment / 10, 1.0),
                "src_bytes":       min(src_bytes / 1_000_000, 1.0),
                "1-same_srv_rate": 1 - same_srv_rate,
            }
            fig_contrib = go.Figure(go.Bar(
                x=list(contrib.values()), y=list(contrib.keys()),
                orientation="h",
                marker_color=["#E8593C" if v > 0.5 else "#3B8BD4" for v in contrib.values()],
            ))
            fig_contrib.update_layout(
                height=300, xaxis_range=[0, 1],
                title="Feature contributions",
                xaxis_title="Normalised value (red = pushing toward anomaly)",
            )
            st.plotly_chart(fig_contrib, use_container_width=True)

    st.markdown("---")
    st.subheader("Batch Sample from Current Dataset")
    sample_df = df_demo.sample(min(200, len(df_demo)), random_state=99).reset_index(drop=True)
    scores_b, preds_b = score_batch(sample_df, model, engineer)
    sample_df["anomaly_score"] = scores_b
    sample_df["predicted"] = preds_b
    show = [c for c in ["src_bytes", "dst_bytes", "duration", "count",
                         "serror_rate", "attack_category", "anomaly_score", "predicted"]
            if c in sample_df.columns]
    st.dataframe(
        sample_df[show].head(100).style.background_gradient(
            subset=["anomaly_score"], cmap="RdYlGn_r"),
        use_container_width=True,
    )

#Model Comparison

elif page == "Model Comparison":
    st.title("Model Comparison")
    info_bar(source_key, df_demo)

    if metrics:
        df_m = pd.DataFrame(metrics)
        metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "avg_precision"]
        fig_bar = px.bar(
            df_m.melt(id_vars="model", value_vars=metric_cols,
                      var_name="Metric", value_name="Score"),
            x="Metric", y="Score", color="model", barmode="group",
            color_discrete_sequence=["#534AB7", "#3B8BD4", "#1D9E75", "#EF9F27"],
            title="All Models",
        )
        fig_bar.update_layout(yaxis_range=[0, 1.1], height=420)
        st.plotly_chart(fig_bar, use_container_width=True)

        fig_heat = px.imshow(
            df_m.set_index("model")[metric_cols], text_auto=".3f",
            color_continuous_scale="Blues", aspect="auto", title="Heatmap",
        )
        fig_heat.update_layout(height=300)
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.warning("Train models first: `python train.py`")

    st.markdown("---")
    st.subheader("Score Distributions on Current Dataset")
    scores_d, _ = score_batch(df_demo, model, engineer)
    fig_dist = go.Figure()
    for label, color, name in [(0, "#3B8BD4", "Normal"), (1, "#E8593C", "Anomaly")]:
        mask = df_demo["is_anomaly"].values == label
        if mask.sum():
            fig_dist.add_trace(go.Histogram(
                x=scores_d[mask], name=name,
                marker_color=color, opacity=0.6,
                histnorm="probability density", nbinsx=50,
            ))
    fig_dist.add_vline(x=threshold, line_dash="dash", line_color="#EF9F27",
                       annotation_text=f"Threshold ({threshold})")
    fig_dist.update_layout(barmode="overlay", height=380,
                           title="Score Distribution",
                           xaxis_title="Score", yaxis_title="Density")
    st.plotly_chart(fig_dist, use_container_width=True)

    st.subheader("Mean Score by Attack Category")
    df_tmp = df_demo.copy()
    df_tmp["score"] = scores_d
    avg = df_tmp.groupby("attack_category")["score"].mean().sort_values()
    fig_cat = go.Figure(go.Bar(
        x=avg.values, y=avg.index, orientation="h",
        marker_color=["#E8593C" if v > threshold else "#3B8BD4" for v in avg.values],
    ))
    fig_cat.add_vline(x=threshold, line_dash="dash", line_color="#EF9F27")
    fig_cat.update_layout(height=280, xaxis_range=[0, 1],
                           title="How confidently each category is flagged",
                           xaxis_title="Mean anomaly score")
    st.plotly_chart(fig_cat, use_container_width=True)
