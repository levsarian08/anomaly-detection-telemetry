"""
Evaluation utilities for anomaly detection on NAB.

NAB labels are single-point timestamps — the anomaly is a brief event
and only the peak moment is labeled. Strict point-level F1 therefore
punishes any detection that extends beyond that exact timestep.

We use WINDOWED evaluation: a predicted anomaly is a true positive if
it falls within `window` timesteps of any labeled point. This is the
standard approach for event-level anomaly benchmarks.

Also includes:
  - Threshold sweep for precision/recall tradeoff
  - Plotly 3-panel visualisation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import roc_auc_score


# ── Windowed evaluation ───────────────────────────────────────────────────────

def windowed_labels(labels: np.ndarray, window: int = 100) -> np.ndarray:
    """
    Expand point labels into windows of ± `window` timesteps.

    Any prediction landing inside an expanded window counts as a TP.
    This is the standard NAB evaluation convention.
    """
    expanded = labels.copy()
    anomaly_points = np.where(labels == 1)[0]
    for idx in anomaly_points:
        lo = max(0, idx - window)
        hi = min(len(labels), idx + window + 1)
        expanded[lo:hi] = 1
    return expanded


def compute_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray | None = None,
    window: int = 100,
) -> dict:
    """
    Compute windowed precision, recall, F1, and AUC-ROC.

    A prediction is a TP if it falls within `window` timesteps of a
    labeled anomaly point. This handles NAB's sparse single-point labels.

    Parameters
    ----------
    preds   : (T,) binary predictions
    labels  : (T,) binary ground truth (point labels)
    scores  : (T,) continuous anomaly scores (for AUC)
    window  : half-width of the detection window in timesteps
    """
    expanded = windowed_labels(labels, window)

    tp = int(((preds == 1) & (expanded == 1)).sum())
    fp = int(((preds == 1) & (expanded == 0)).sum())
    fn = int(((preds == 0) & (labels  == 1)).sum())   # strict for FN

    precision = tp / (tp + fp + 1e-9)
    recall    = tp / (tp + fn + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)

    result = {
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "tp": tp, "fp": fp, "fn": fn,
    }

    if scores is not None and labels.sum() > 0:
        try:
            result["auc_roc"] = roc_auc_score(labels, scores)
        except Exception:
            result["auc_roc"] = float("nan")

    return result


# ── Threshold selection ───────────────────────────────────────────────────────

def threshold_sweep(
    scores: np.ndarray,
    labels: np.ndarray,
    window: int = 100,
    n_steps: int = 200,
) -> pd.DataFrame:
    """Sweep thresholds and compute windowed F1 at each step."""
    thresholds = np.linspace(scores.min(), scores.max(), n_steps)
    rows = []
    for t in thresholds:
        preds = (scores >= t).astype(int)
        m = compute_metrics(preds, labels, window=window)
        rows.append({"threshold": t, **m})
    return pd.DataFrame(rows)


def best_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    window: int = 100,
) -> float:
    """Return the threshold that maximises windowed F1."""
    df = threshold_sweep(scores, labels, window=window)
    return float(df.loc[df["f1"].idxmax(), "threshold"])


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_anomaly_scores(
    signal: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    channel: str = "",
    model_name: str = "",
    window: int = 100,
) -> go.Figure:
    """
    Interactive Plotly figure: 3 stacked panels.
      1. Raw sensor signal with labeled anomaly bands
      2. Anomaly score with threshold line
      3. Ground truth (expanded window) vs predictions
    """
    T  = len(scores)
    t  = np.arange(T)
    sig = signal[:, 0] if signal.ndim > 1 else signal
    expanded = windowed_labels(labels, window)

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=["Sensor signal", "Anomaly score", "Predictions vs ground truth"],
        row_heights=[0.35, 0.35, 0.30],
    )

    # Panel 1 — signal + anomaly shading
    fig.add_trace(
        go.Scatter(x=t, y=sig, mode="lines",
                   line=dict(color="#6366f1", width=0.8), name="Signal"),
        row=1, col=1,
    )
    _add_anomaly_bands(fig, t, expanded, row=1, color="rgba(239,68,68,0.15)")

    # Panel 2 — anomaly score + threshold
    fig.add_trace(
        go.Scatter(x=t, y=scores, mode="lines",
                   line=dict(color="#f59e0b", width=0.9), name="Anomaly score"),
        row=2, col=1,
    )
    if preds is not None and preds.any():
        threshold_val = float(scores[preds == 1].min())
        fig.add_hline(
            y=threshold_val, line_dash="dash", line_color="rgba(239,68,68,0.7)",
            annotation_text="threshold", annotation_position="top right",
            row=2, col=1,
        )

    # Panel 3 — expanded GT vs predictions
    fig.add_trace(
        go.Scatter(x=t, y=expanded.astype(float), mode="lines",
                   line=dict(color="rgba(239,68,68,0.7)", width=1.5),
                   name=f"GT window (±{window})", fill="tozeroy",
                   fillcolor="rgba(239,68,68,0.15)"),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(x=t, y=preds.astype(float) * 0.8, mode="lines",
                   line=dict(color="rgba(99,102,241,0.8)", width=1.5),
                   name="Predicted", fill="tozeroy",
                   fillcolor="rgba(99,102,241,0.15)"),
        row=3, col=1,
    )

    title = f"Channel: {channel.split('/')[-1]}" + (f" — {model_name}" if model_name else "")
    fig.update_layout(
        title=title, height=600, template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=50, r=20, t=60, b=40),
    )
    fig.update_xaxes(showgrid=False)
    return fig


def _add_anomaly_bands(fig, t, labels, row, color):
    in_seg, start = False, 0
    for i, lbl in enumerate(labels):
        if lbl == 1 and not in_seg:
            in_seg, start = True, t[i]
        elif lbl == 0 and in_seg:
            in_seg = False
            fig.add_vrect(x0=start, x1=t[i - 1], fillcolor=color,
                          line_width=0, row=row, col=1)
    if in_seg:
        fig.add_vrect(x0=start, x1=t[-1], fillcolor=color,
                      line_width=0, row=row, col=1)
