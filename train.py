"""
End-to-end training script for NAB dataset.

Usage
-----
    # Train both models on one AWS CloudWatch channel
    python train.py --channel realAWSCloudwatch/ec2_cpu_utilization_24ae8d

    # Train only LSTM AE
    python train.py --channel realAWSCloudwatch/ec2_cpu_utilization_24ae8d --model lstm

    # Train on all AWS CloudWatch channels
    python train.py --all-channels --output results/summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data.download import load_channel, list_channels
from src.data.preprocess import prepare_channel, TEST_STRIDE
from src.models.isolation_forest import IFAnomalyDetector
from src.models.lstm_autoencoder import LSTMAEDetector
from src.evaluate import compute_metrics, best_threshold

MODEL_DIR   = Path("models")
RESULTS_DIR = Path("results")

DEFAULT_CHANNEL = "realAWSCloudwatch/ec2_cpu_utilization_24ae8d"


def train_channel(channel: str, model_type: str, epochs: int, verbose: bool) -> dict:
    print(f"\n{'='*60}")
    print(f"  Channel : {channel}")
    print(f"{'='*60}")

    raw  = load_channel(channel)
    data = prepare_channel(raw)

    n_test      = len(raw["test"])
    test_labels = data["test_labels"]
    results     = {"channel": channel, "n_anomalies": int(test_labels.sum())}

    if test_labels.sum() == 0:
        print("  [!] No anomalies in test split — skipping evaluation.")
        return results

    # ── Isolation Forest ──────────────────────────────────────────────────────
    if model_type in ("if", "both"):
        print("\n[Isolation Forest]")
        det = IFAnomalyDetector(n_estimators=200)
        det.fit(data["train_if"])

        scores_win = det.score(data["test_if"])
        scores_ts  = det.window_scores_to_timestep(scores_win, n_test)
        thresh     = best_threshold(scores_ts, test_labels)
        preds      = (scores_ts >= thresh).astype(int)
        m          = compute_metrics(preds, test_labels, scores_ts)

        print(f"  F1={m['f1']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}  AUC={m.get('auc_roc', float('nan')):.4f}")

        # Save using channel name with / replaced by _
        safe = channel.replace("/", "_")
        det.save(MODEL_DIR / f"{safe}_if.pkl")

        results.update({k: round(m[k], 4) for k in ["f1", "precision", "recall"] if k in m})
        results["if_auc"] = round(m.get("auc_roc", float("nan")), 4)

    # ── LSTM Autoencoder ──────────────────────────────────────────────────────
    if model_type in ("lstm", "both"):
        print("\n[LSTM Autoencoder]")
        n_features = data["train_seq"].shape[2]
        det = LSTMAEDetector(input_size=n_features)
        det.fit(data["train_seq"], epochs=epochs, verbose=verbose)

        scores_win = det.score(data["test_seq"])
        scores_ts  = det.window_scores_to_timestep(scores_win, n_test, stride=TEST_STRIDE)
        thresh     = best_threshold(scores_ts, test_labels)
        preds      = (scores_ts >= thresh).astype(int)
        m          = compute_metrics(preds, test_labels, scores_ts)

        print(f"  F1={m['f1']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}  AUC={m.get('auc_roc', float('nan')):.4f}")

        safe = channel.replace("/", "_")
        det.save(MODEL_DIR / f"{safe}_lstm.pt")

        results["lstm_f1"]  = round(m["f1"], 4)
        results["lstm_auc"] = round(m.get("auc_roc", float("nan")), 4)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default=DEFAULT_CHANNEL)
    parser.add_argument("--all-channels", action="store_true")
    parser.add_argument("--model", choices=["if", "lstm", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output", default="results/summary.csv")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    channels = list_channels() if args.all_channels else [args.channel]
    rows = []

    for ch in channels:
        try:
            rows.append(train_channel(ch, args.model, args.epochs, not args.quiet))
        except Exception as e:
            print(f"  [!] Skipping {ch}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(f"\nResults → {args.output}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
