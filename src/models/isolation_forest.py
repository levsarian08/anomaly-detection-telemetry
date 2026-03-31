"""
Isolation Forest anomaly detector.

Wraps sklearn's IsolationForest with:
  - Threshold calibration on held-out training windows
  - Window-to-timestep score expansion
  - Save/load for the Streamlit dashboard
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

from src.data.preprocess import WINDOW_SIZE, TEST_STRIDE


class IFAnomalyDetector:
    """
    Isolation Forest wrapper for sliding-window telemetry anomaly detection.

    Parameters
    ----------
    n_estimators   : number of trees (100 is usually sufficient)
    contamination  : expected anomaly fraction; use 'auto' to skip
                     internal threshold and rely on our own calibration
    random_state   : reproducibility seed
    """

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float | str = "auto",
        random_state: int = 42,
    ):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.threshold: float | None = None

    def fit(self, X_train: np.ndarray, percentile: float = 99.0) -> "IFAnomalyDetector":
        """
        Fit on normal (training) windows and calibrate the anomaly threshold.

        Parameters
        ----------
        X_train    : (N, flat_features) window feature matrix
        percentile : anomaly score percentile used as the decision threshold.
                     Higher = fewer false positives, lower = fewer false negatives.
        """
        self.model.fit(X_train)

        # score_samples returns higher values for normal, lower for anomalies.
        # We negate so that high = anomalous (consistent with our LSTM AE convention).
        train_scores = -self.model.score_samples(X_train)
        self.threshold = float(np.percentile(train_scores, percentile))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores (higher = more anomalous)."""
        return -self.model.score_samples(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary window predictions (1 = anomaly)."""
        if self.threshold is None:
            raise RuntimeError("Call fit() before predict().")
        return (self.score(X) > self.threshold).astype(int)

    def window_scores_to_timestep(
        self, scores: np.ndarray, n_timesteps: int
    ) -> np.ndarray:
        """
        Map per-window scores back to per-timestep scores.
        Each timestep receives the max score across all windows that cover it.

        Parameters
        ----------
        scores      : (N_windows,) anomaly score per window
        n_timesteps : length of the original test sequence

        Returns
        -------
        ts_scores : (n_timesteps,) per-timestep anomaly score
        """
        ts_scores = np.zeros(n_timesteps)
        counts = np.zeros(n_timesteps)
        for i, score in enumerate(scores):
            start = i * TEST_STRIDE
            end = start + WINDOW_SIZE
            ts_scores[start:end] = np.maximum(ts_scores[start:end], score)
        return ts_scores

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "threshold": self.threshold}, f)

    @classmethod
    def load(cls, path: str | Path) -> "IFAnomalyDetector":
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj = cls()
        obj.model = state["model"]
        obj.threshold = state["threshold"]
        return obj
