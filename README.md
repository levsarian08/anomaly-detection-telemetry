# Telemetry Anomaly Detection

Anomaly detection on NASA SMAP spacecraft telemetry using **Isolation Forest** and an **LSTM Autoencoder**. Flags abnormal sensor readings in satellite telemetry streams — a problem directly relevant to any network health monitoring or signal integrity pipeline.

Built with a real-world benchmark dataset (NASA SMAP/MSL) that includes labeled ground-truth anomalies, enabling rigorous model evaluation.

---

## Results (AWS CloudWatch, 7 evaluated channels)

| Model              | Mean F1 | Mean AUC |
|--------------------|---------|----------|
| Isolation Forest   |  0.83   |  0.78    |
| LSTM Autoencoder   |  0.78   |  0.70    |

IF outperforms on sudden spike anomalies (e.g. grok_asg_anomaly, F1=1.0 vs 0.32).
LSTM outperforms on gradual/subtle pattern shifts (e.g. rds_cpu_utilization, F1=1.0 vs 0.53).

---

## Project Structure

```
anomaly-detection-telemetry/
├── src/
│   ├── data/
│   │   ├── download.py          # fetch + extract SMAP dataset
│   │   └── preprocess.py        # windowing, normalization, splits
│   ├── models/
│   │   ├── isolation_forest.py  # IF wrapper with window features
│   │   └── lstm_autoencoder.py  # PyTorch seq-to-seq AE
│   └── evaluate.py              # metrics, threshold tuning, plots
├── notebooks/
│   └── eda_and_results.ipynb    # EDA + full results walkthrough
├── app/
│   └── dashboard.py             # Streamlit anomaly explorer
├── train.py                     # end-to-end training script
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/your-username/anomaly-detection-telemetry.git
cd anomaly-detection-telemetry
pip install -r requirements.txt

# 2. Download the SMAP dataset (~80MB)
python -m src.data.download

# 3. Train both models on a channel (e.g. T-1)
python train.py --channel T-1

# 4. Launch the interactive dashboard
streamlit run app/dashboard.py
```

---

## Dataset

**NASA SMAP (Soil Moisture Active Passive)** satellite and **MSL (Mars Science Laboratory)** rover telemetry. Collected by NASA's Jet Propulsion Laboratory, it contains multivariate sensor readings with expert-labeled anomaly intervals.

- 55 channels, ~1.5M timesteps
- Anomaly rate: ~13% of timesteps
- Labels: point and contextual anomalies

Source: [Hundman et al., KDD 2018](https://dl.acm.org/doi/10.1145/3219819.3219845)

---

## Approach

### 1. Isolation Forest (Baseline)
Each sliding window is flattened and augmented with statistical features (mean, std, min, max, rate of change). Trained on the normal portion of training data. Anomaly score is the negative mean path length across trees.

### 2. LSTM Autoencoder
A sequence-to-sequence model that learns to reconstruct normal windows. At inference, high reconstruction error (MSE) signals an anomaly. Threshold is set at the 99th percentile of training reconstruction errors.

Both models use **point-adjusted evaluation**: if any timestep in an anomaly segment is detected, the entire segment is credited as detected (standard for this benchmark).

---
## Dashboard

Interactive anomaly explorer built with Streamlit. Switch between models,
adjust the detection threshold, and compare results across channels.

![Isolation Forest](screenshots/dashboard_if.png)
![LSTM Autoencoder](screenshots/dashboard_lstm.png)

## Tech Stack

`Python` · `PyTorch` · `Scikit-learn` · `Pandas` · `NumPy` · `Streamlit` · `Plotly` · `Matplotlib`
