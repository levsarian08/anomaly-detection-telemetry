"""
LSTM Autoencoder for unsupervised anomaly detection.

Architecture
------------
  Encoder : LSTM  → latent vector
  Bottleneck : Linear compress → Linear expand
  Decoder : LSTM → Linear projection → reconstructed sequence

Anomaly score: mean squared reconstruction error over a window.
Threshold    : 99th percentile of training reconstruction errors.

Training is done on the normal (training) portion only.
At inference, windows with reconstruction error above the threshold are flagged.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


# ── Model definition ─────────────────────────────────────────────────────────

class LSTMEncoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=0.1 if num_layers > 1 else 0.0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        _, (h_n, _) = self.lstm(x)
        return h_n[-1]  # last-layer hidden: (B, hidden_size)


class LSTMDecoder(nn.Module):
    def __init__(
        self, hidden_size: int, output_size: int, num_layers: int, seq_len: int
    ):
        super().__init__()
        self.seq_len = seq_len
        self.lstm = nn.LSTM(
            hidden_size, hidden_size, num_layers,
            batch_first=True, dropout=0.1 if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Repeat latent vector across time dimension
        x = z.unsqueeze(1).repeat(1, self.seq_len, 1)  # (B, T, hidden)
        out, _ = self.lstm(x)                           # (B, T, hidden)
        return self.fc(out)                             # (B, T, output_size)


class LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        latent_size: int = 32,
        num_layers: int = 2,
        seq_len: int = 64,
    ):
        super().__init__()
        self.encoder = LSTMEncoder(input_size, hidden_size, num_layers)
        self.fc_enc = nn.Linear(hidden_size, latent_size)
        self.fc_dec = nn.Linear(latent_size, hidden_size)
        self.decoder = LSTMDecoder(hidden_size, input_size, num_layers, seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        z = torch.relu(self.fc_enc(z))
        z = torch.relu(self.fc_dec(z))
        return self.decoder(z)


# ── Trainer / inference wrapper ──────────────────────────────────────────────

class LSTMAEDetector:
    """
    Training and inference wrapper for the LSTM Autoencoder.

    Parameters
    ----------
    input_size  : number of sensor channels (features per timestep)
    hidden_size : LSTM hidden dimension
    latent_size : bottleneck dimension
    num_layers  : LSTM depth
    seq_len     : window length (must match preprocess.WINDOW_SIZE)
    lr          : Adam learning rate
    device      : 'cuda', 'mps', or 'cpu' (auto-detected if None)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        latent_size: int = 32,
        num_layers: int = 2,
        seq_len: int = 64,
        lr: float = 1e-3,
        device: str | None = None,
    ):
        if device is None:
            device = (
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu"
            )
        self.device = device
        self.seq_len = seq_len

        self.model = LSTMAutoencoder(
            input_size=input_size,
            hidden_size=hidden_size,
            latent_size=latent_size,
            num_layers=num_layers,
            seq_len=seq_len,
        ).to(device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss(reduction="none")
        self.threshold: float | None = None

    def fit(
        self,
        X_train: np.ndarray,
        epochs: int = 30,
        batch_size: int = 256,
        percentile: float = 99.0,
        verbose: bool = True,
    ) -> "LSTMAEDetector":
        """
        Train on normal windows and calibrate the reconstruction threshold.

        Parameters
        ----------
        X_train    : (N, W, F) sliding windows from training data
        epochs     : training epochs
        batch_size : mini-batch size
        percentile : threshold percentile on training reconstruction errors
        """
        X_t = torch.tensor(X_train, dtype=torch.float32)
        loader = DataLoader(
            TensorDataset(X_t), batch_size=batch_size, shuffle=True
        )

        self.model.train()
        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                recon = self.model(batch)
                loss = self.criterion(recon, batch).mean()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                epoch_loss += loss.item() * len(batch)

            if verbose and (epoch % 5 == 0 or epoch == 1):
                avg = epoch_loss / len(X_train)
                print(f"  Epoch {epoch:>3}/{epochs}  loss={avg:.6f}")

        # Calibrate threshold on training reconstruction errors
        train_scores = self.score(X_train)
        self.threshold = float(np.percentile(train_scores, percentile))
        return self

    @torch.no_grad()
    def score(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """
        Compute per-window mean squared reconstruction error.

        Returns
        -------
        scores : (N,) anomaly scores — higher is more anomalous
        """
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32)
        loader = DataLoader(TensorDataset(X_t), batch_size=batch_size)
        scores = []
        for (batch,) in loader:
            batch = batch.to(self.device)
            recon = self.model(batch)
            mse = self.criterion(recon, batch).mean(dim=(1, 2))  # per window
            scores.append(mse.cpu().numpy())
        return np.concatenate(scores)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary window predictions (1 = anomaly)."""
        if self.threshold is None:
            raise RuntimeError("Call fit() before predict().")
        return (self.score(X) > self.threshold).astype(int)

    def window_scores_to_timestep(
        self, scores: np.ndarray, n_timesteps: int, stride: int = 1
    ) -> np.ndarray:
        """Map per-window scores to per-timestep scores (max-pooling)."""
        ts_scores = np.zeros(n_timesteps)
        for i, score in enumerate(scores):
            start = i * stride
            end = start + self.seq_len
            ts_scores[start:end] = np.maximum(ts_scores[start:end], score)
        return ts_scores

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "threshold": self.threshold,
                "config": {
                    "input_size": self.model.encoder.lstm.input_size,
                    "hidden_size": self.model.encoder.lstm.hidden_size,
                    "seq_len": self.seq_len,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "LSTMAEDetector":
        ckpt = torch.load(path, map_location="cpu")
        cfg = ckpt["config"]
        obj = cls(input_size=cfg["input_size"], hidden_size=cfg["hidden_size"], seq_len=cfg["seq_len"])
        obj.model.load_state_dict(ckpt["model_state"])
        obj.threshold = ckpt["threshold"]
        return obj
