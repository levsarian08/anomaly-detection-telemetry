"""
Data loader for the NAB (Numenta Anomaly Benchmark) dataset.

NAB structure (after manual download):
    data/raw/nab/       <- CSV files organised in subdirectories
    data/raw/labels/    <- combined_labels.json with anomaly timestamps

Each CSV has two columns: timestamp, value.
Labels are stored as a dict mapping "subdir/file.csv" -> [anomaly_timestamp, ...]
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

NAB_DIR   = Path("data/raw/nab")
LABEL_PATH = Path("data/raw/labels/combined_labels.json")

TRAIN_RATIO = 0.70   # first 70% of each series used for training


def list_channels(subset: str | None = "realAWSCloudwatch") -> list[str]:
    """
    Return available channel names (relative path without .csv extension).

    Parameters
    ----------
    subset : if given, only return channels from this subdirectory.
             Use None to list all channels.
             Good options: 'realAWSCloudwatch', 'realKnownCause', 'realAdExchange'
    """
    if not NAB_DIR.exists():
        raise FileNotFoundError(
            f"NAB data not found at {NAB_DIR}. "
            "Make sure you ran:\n"
            "  mv ~/Downloads/NAB-master/data ~/Desktop/anomalyproj/data/raw/nab"
        )
    channels = sorted(
        str(p.relative_to(NAB_DIR)).replace(".csv", "")
        for p in NAB_DIR.rglob("*.csv")
    )
    if subset:
        channels = [c for c in channels if c.startswith(subset)]
    return channels


def load_channel(channel: str) -> dict:
    """
    Load a single NAB channel and return train/test arrays + anomaly intervals.

    Parameters
    ----------
    channel : relative path without .csv, e.g.
              'realAWSCloudwatch/ec2_cpu_utilization_24ae8d'

    Returns
    -------
    dict with keys: channel, train, test, labels, timestamps
    """
    csv_path = NAB_DIR / f"{channel}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Channel file not found: {csv_path}")

    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    values = df["value"].values.astype(np.float32).reshape(-1, 1)

    split = int(len(values) * TRAIN_RATIO)
    train = values[:split]
    test  = values[split:]

    # ── Load anomaly labels ───────────────────────────────────────────────────
    with open(LABEL_PATH) as f:
        all_labels = json.load(f)

    key = f"{channel}.csv"
    anomaly_timestamps = all_labels.get(key, [])

    # Convert anomaly timestamps → [start, end] index pairs in test split
    ts_series = df["timestamp"]
    anomaly_seqs = []
    for ts_str in anomaly_timestamps:
        ts = pd.Timestamp(ts_str)
        # Find nearest row index
        diffs = (ts_series - ts).abs()
        global_idx = int(diffs.idxmin())
        if global_idx >= split:
            local_idx = global_idx - split
            anomaly_seqs.append([local_idx, local_idx])

    return {
        "channel":    channel,
        "train":      train,
        "test":       test,
        "labels":     anomaly_seqs,
        "timestamps": df["timestamp"].values,
        "split_idx":  split,
    }


if __name__ == "__main__":
    channels = list_channels()
    print(f"AWS CloudWatch channels ({len(channels)}):")
    for c in channels:
        print(f"  {c}")

    # Quick sanity check on first channel
    ch = channels[0]
    data = load_channel(ch)
    print(f"\nLoaded: {ch}")
    print(f"  Train : {data['train'].shape}")
    print(f"  Test  : {data['test'].shape}")
    print(f"  Anomalies in test: {len(data['labels'])}")
