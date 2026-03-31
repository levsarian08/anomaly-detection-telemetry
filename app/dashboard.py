"""
Streamlit dashboard — interactive anomaly explorer.

Launch with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Telemetry Anomaly Explorer",
    page_icon="🛰️",
    layout="wide",
)

st.title("🛰️ Telemetry Anomaly Explorer")
st.caption("NASA SMAP/MSL spacecraft sensor data — Isolation Forest vs. LSTM Autoencoder")

# ── Imports (deferred so page loads fast) ────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.download import load_channel, list_channels
from src.data.preprocess import prepare_channel, TEST_STRIDE, WINDOW_SIZE
from src.models.isolation_forest import IFAnomalyDetector
from src.models.lstm_autoencoder import LSTMAEDetector
from src.evaluate import compute_metrics, best_threshold, plot_anomaly_scores

MODEL_DIR = Path("models")


# ── Sidebar controls ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")

    available = list_channels(subset="realAWSCloudwatch")
    channel = st.selectbox("Channel", available, index=0)

    model_choice = st.radio("Model", ["Isolation Forest", "LSTM Autoencoder", "Compare both"])

    st.markdown("---")
    st.subheader("Threshold override")
    use_custom_threshold = st.checkbox("Custom threshold", value=False)
    custom_threshold = st.slider(
        "Percentile cutoff", min_value=80, max_value=99, value=95, step=1,
        disabled=not use_custom_threshold,
        help="Override the best-F1 threshold with a manual percentile.",
    )

    st.markdown("---")
    st.caption(f"Train models first with:\n```\npython train.py --channel {channel or 'realAWSCloudwatch/ec2_cpu_utilization_24ae8d'}\n```")


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading channel data...")
def load_data(ch: str):
    raw = load_channel(ch)
    return prepare_channel(raw), raw["test"]


data, test_raw = load_data(channel)
test_labels = data["test_labels"]
n_test = len(test_raw)

st.markdown(f"**Channel `{channel}`** — {n_test:,} timesteps · "
            f"{int(test_labels.sum()):,} labeled anomalous ({100*test_labels.mean():.1f}%)")


# ── Model loading / inference ─────────────────────────────────────────────────
def run_if(data, n_test, threshold_pct) -> tuple[np.ndarray, np.ndarray]:
    safe = channel.replace("/", "_")
    model_path = MODEL_DIR / f"{safe}_if.pkl"
    if model_path.exists():
        det = IFAnomalyDetector.load(model_path)
    else:
        st.warning("No saved IF model found. Training now (may take ~30s)...")
        det = IFAnomalyDetector().fit(data["train_if"])

    scores_win = det.score(data["test_if"])
    scores_ts = det.window_scores_to_timestep(scores_win, n_test)

    if use_custom_threshold:
        thresh = float(np.percentile(scores_ts, threshold_pct))
    else:
        thresh = best_threshold(scores_ts, test_labels)

    preds = (scores_ts >= thresh).astype(int)
    return scores_ts, preds


def run_lstm(data, n_test, threshold_pct) -> tuple[np.ndarray, np.ndarray]:
    safe = channel.replace("/", "_")
    model_path = MODEL_DIR / f"{safe}_lstm.pt"
    if model_path.exists():
        det = LSTMAEDetector.load(model_path)
    else:
        st.warning("No saved LSTM model found. Training now (may take a few minutes)...")
        n_features = data["train_seq"].shape[2]
        det = LSTMAEDetector(input_size=n_features)
        det.fit(data["train_seq"], epochs=30, verbose=False)

    scores_win = det.score(data["test_seq"])
    scores_ts = det.window_scores_to_timestep(scores_win, n_test, stride=TEST_STRIDE)

    if use_custom_threshold:
        thresh = float(np.percentile(scores_ts, threshold_pct))
    else:
        thresh = best_threshold(scores_ts, test_labels)

    preds = (scores_ts >= thresh).astype(int)
    return scores_ts, preds


# ── Display ───────────────────────────────────────────────────────────────────
def show_metrics(metrics: dict, model_name: str):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("F1", f"{metrics['f1']:.3f}")
    col2.metric("Precision", f"{metrics['precision']:.3f}")
    col3.metric("Recall", f"{metrics['recall']:.3f}")
    col4.metric("AUC-ROC", f"{metrics.get('auc_roc', float('nan')):.3f}")


signal = test_raw if test_raw.ndim > 1 else test_raw.reshape(-1, 1)

if model_choice in ("Isolation Forest", "Compare both"):
    with st.spinner("Running Isolation Forest..."):
        if_scores, if_preds = run_if(data, n_test, custom_threshold)
    if_metrics = compute_metrics(if_preds, test_labels, if_scores)

    st.subheader("Isolation Forest")
    show_metrics(if_metrics, "Isolation Forest")
    fig = plot_anomaly_scores(signal, if_scores, test_labels, if_preds,
                              channel=channel, model_name="Isolation Forest")
    st.plotly_chart(fig, use_container_width=True)

if model_choice in ("LSTM Autoencoder", "Compare both"):
    with st.spinner("Running LSTM Autoencoder..."):
        lstm_scores, lstm_preds = run_lstm(data, n_test, custom_threshold)
    lstm_metrics = compute_metrics(lstm_preds, test_labels, lstm_scores)

    st.subheader("LSTM Autoencoder")
    show_metrics(lstm_metrics, "LSTM Autoencoder")
    fig = plot_anomaly_scores(signal, lstm_scores, test_labels, lstm_preds,
                              channel=channel, model_name="LSTM Autoencoder")
    st.plotly_chart(fig, use_container_width=True)

if model_choice == "Compare both":
    st.subheader("Head-to-head")
    compare_df = {
        "Model": ["Isolation Forest", "LSTM Autoencoder"],
        "F1": [if_metrics["f1"], lstm_metrics["f1"]],
        "Precision": [if_metrics["precision"], lstm_metrics["precision"]],
        "Recall": [if_metrics["recall"], lstm_metrics["recall"]],
        "AUC-ROC": [if_metrics.get("auc_roc", float("nan")), lstm_metrics.get("auc_roc", float("nan"))],
    }
    import pandas as pd
    st.dataframe(
        pd.DataFrame(compare_df).style.highlight_max(
            subset=["F1", "Precision", "Recall", "AUC-ROC"], color="#d4f1c7"
        ),
        use_container_width=True,
    )
