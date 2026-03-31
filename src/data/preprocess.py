"""
Preprocessing pipeline for SMAP/MSL telemetry.

Handles:
  - Min-max normalization fitted on training data only (no leakage)
  - Sliding window extraction for both IF (flat features) and LSTM AE (sequences)
  - Binary anomaly label array aligned to test timesteps
  - Statistical feature engineering for Isolation Forest
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler


# ── Window parameters ────────────────────────────────────────────────────────
WINDOW_SIZE = 64   # timesteps per window
STRIDE = 1         # stride during training (1 = dense; increase for speed)
TEST_STRIDE = 1    # stride during inference


def build_label_array(n_timesteps: int, anomaly_sequences: list) -> np.ndarray:
    """
    Convert a list of [start, end] anomaly intervals to a binary array.

    Parameters
    ----------
    n_timesteps       : length of the test sequence
    anomaly_sequences : list of [start, end] pairs (inclusive)

    Returns
    -------
    labels : np.ndarray of shape (n_timesteps,), dtype int
    """
    labels = np.zeros(n_timesteps, dtype=int)
    for start, end in anomaly_sequences:
        labels[start : end + 1] = 1
    return labels


def normalize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit a MinMaxScaler on training data; apply to both splits.
    Fit is on train only — prevents data leakage.
    """
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train)
    test_scaled = scaler.transform(test)
    return train_scaled, test_scaled, scaler


def sliding_windows(data: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    """
    Extract overlapping sliding windows from a time series.

    Parameters
    ----------
    data        : (T, n_features) array
    window_size : number of timesteps per window
    stride      : step size between consecutive windows

    Returns
    -------
    windows : (N, window_size, n_features) array
    """
    T, n_features = data.shape
    starts = range(0, T - window_size + 1, stride)
    windows = np.stack([data[i : i + window_size] for i in starts])
    return windows  # (N, W, F)


def window_labels(labels: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    """
    Assign a label to each window: 1 if ANY timestep in the window is anomalous.
    This is the standard labelling scheme for windowed anomaly detection.
    """
    starts = range(0, len(labels) - window_size + 1, stride)
    return np.array([int(labels[i : i + window_size].any()) for i in starts])


# ── Isolation Forest feature engineering ────────────────────────────────────

def _window_stats(windows: np.ndarray) -> np.ndarray:
    """
    Compute per-window statistical features from raw windows.

    Features per channel: mean, std, min, max, peak-to-peak, mean abs diff.
    Output shape: (N, n_features * 6)
    """
    mean = windows.mean(axis=1)                       # (N, F)
    std = windows.std(axis=1)
    minimum = windows.min(axis=1)
    maximum = windows.max(axis=1)
    ptp = maximum - minimum                           # peak-to-peak
    mad = np.abs(np.diff(windows, axis=1)).mean(axis=1)  # mean abs delta

    return np.concatenate([mean, std, minimum, maximum, ptp, mad], axis=1)


def make_if_features(data: np.ndarray, stride: int = STRIDE) -> np.ndarray:
    """
    Build flat feature matrix for Isolation Forest from raw time series.

    Returns (N_windows, n_features * 6)
    """
    windows = sliding_windows(data, WINDOW_SIZE, stride)
    return _window_stats(windows)


# ── Convenience wrapper ──────────────────────────────────────────────────────

def prepare_channel(channel_data: dict) -> dict:
    """
    Full preprocessing pipeline for a single channel dict
    (as returned by src.data.download.load_channel).

    Returns a dict with everything both models need:
        train_seq    : (N, W, F)  sequences for LSTM AE training
        test_seq     : (N, W, F)  sequences for LSTM AE inference
        train_if     : (N, F*6)   flat features for IF training
        test_if      : (N, F*6)   flat features for IF inference
        test_labels  : (T,)       binary label per test timestep
        win_labels   : (N,)       binary label per test window
        scaler       : fitted MinMaxScaler
        channel      : str
    """
    train_raw = channel_data["train"]
    test_raw = channel_data["test"]
    anomaly_seqs = channel_data["labels"]

    # 2-D guarantee (some channels are 1-D in the dataset)
    if train_raw.ndim == 1:
        train_raw = train_raw.reshape(-1, 1)
    if test_raw.ndim == 1:
        test_raw = test_raw.reshape(-1, 1)

    train_scaled, test_scaled, scaler = normalize(train_raw, test_raw)

    test_labels = build_label_array(len(test_scaled), anomaly_seqs)

    train_seq = sliding_windows(train_scaled, WINDOW_SIZE, STRIDE)
    test_seq = sliding_windows(test_scaled, WINDOW_SIZE, TEST_STRIDE)

    train_if = make_if_features(train_scaled, stride=STRIDE)
    test_if = make_if_features(test_scaled, stride=TEST_STRIDE)

    win_labels = window_labels(test_labels, WINDOW_SIZE, TEST_STRIDE)

    return {
        "channel": channel_data["channel"],
        "train_seq": train_seq,
        "test_seq": test_seq,
        "train_if": train_if,
        "test_if": test_if,
        "test_labels": test_labels,
        "win_labels": win_labels,
        "scaler": scaler,
    }
