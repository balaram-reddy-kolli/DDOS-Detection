"""
Inference module — loads all model artifacts and runs predictions.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LSTM definition (must match training exactly)
# ---------------------------------------------------------------------------

class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        h_forward = h_n[-2, :, :]
        h_backward = h_n[-1, :, :]
        hidden = torch.cat([h_forward, h_backward], dim=1)
        return self.classifier(hidden)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

class ModelRegistry:
    """Loads and holds all model artifacts at startup."""

    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts = Path(artifacts_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load feature metadata
        with open(self.artifacts / "features.json") as f:
            meta = json.load(f)
        self.n_features: int = meta["n_features"]
        self.window_size: int = meta["window_size"]
        self.feature_names: List[str] = meta["feature_names"]

        # Models (None until loaded)
        self.rf = None
        self.xgb = None
        self.lstm = None
        self.tft = None
        self._available: List[str] = []

        self._load_all()

    # ------------------------------------------------------------------

    def _load_all(self) -> None:
        # Random Forest
        rf_path = self.artifacts / "rf.pkl"
        if rf_path.exists():
            self.rf = joblib.load(rf_path)
            self._available.append("rf")
            logger.info("Loaded Random Forest")

        # XGBoost
        xgb_path = self.artifacts / "xgb.pkl"
        if xgb_path.exists():
            self.xgb = joblib.load(xgb_path)
            self._available.append("xgb")
            logger.info("Loaded XGBoost")

        # LSTM
        lstm_path = self.artifacts / "lstm.pt"
        if lstm_path.exists():
            self.lstm = LSTMClassifier(input_size=self.n_features).to(self.device)
            self.lstm.load_state_dict(
                torch.load(lstm_path, map_location=self.device, weights_only=True)
            )
            self.lstm.eval()
            self._available.append("lstm")
            logger.info("Loaded LSTM")

        # TFT
        tft_path = self.artifacts / "tft.pt"
        tft_params_path = self.artifacts / "tft_params.json"
        if tft_path.exists() and tft_params_path.exists():
            try:
                self.tft = self._load_tft(tft_path, tft_params_path)
                self._available.append("tft")
                logger.info("Loaded TFT")
            except Exception as e:
                logger.warning("TFT loading failed: %s", e)
        elif tft_path.exists():
            logger.info("TFT weights found but tft_params.json missing — skipped")

        logger.info(f"Available models: {self._available}")

    def _load_tft(self, tft_path: Path, params_path: Path):
        """Reconstruct the TFT model from a dummy TimeSeriesDataSet and load weights."""
        from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
        from pytorch_forecasting.data import NaNLabelEncoder
        from pytorch_forecasting.metrics import CrossEntropy

        with open(params_path) as f:
            params = json.load(f)

        ws = self.window_size
        nf = self.n_features
        me = params.get("max_encoder_length", ws - 1)
        mp = params.get("max_prediction_length", 1)
        fcols = [f"feature_{i}" for i in range(nf)]

        # Build a minimal dummy DataFrame with 2 groups to satisfy TimeSeriesDataSet
        rows = []
        for g in range(2):
            for t in range(ws):
                row = {"time_idx": t, "group_id": str(g), "target": 0}
                for j in range(nf):
                    row[f"feature_{j}"] = 0.0
                rows.append(row)
        dummy_df = pd.DataFrame(rows)

        dummy_ds = TimeSeriesDataSet(
            dummy_df,
            time_idx="time_idx",
            target="target",
            group_ids=["group_id"],
            max_encoder_length=me,
            max_prediction_length=mp,
            min_encoder_length=me,
            time_varying_unknown_reals=fcols,
            target_normalizer=NaNLabelEncoder(),
            allow_missing_timesteps=False,
        )

        tft = TemporalFusionTransformer.from_dataset(
            dummy_ds,
            learning_rate=params.get("learning_rate", 0.001),
            hidden_size=params.get("hidden_size", 32),
            attention_head_size=params.get("attention_head_size", 4),
            dropout=params.get("dropout", 0.1),
            hidden_continuous_size=params.get("hidden_continuous_size", 16),
            output_size=params.get("output_size", 2),
            loss=CrossEntropy(),
        )

        state = torch.load(tft_path, map_location=self.device, weights_only=False)
        tft.load_state_dict(state)
        tft.eval()
        tft.to(self.device)
        self._tft_dataset = dummy_ds  # keep for dataloader creation
        return tft

    @property
    def available_models(self) -> List[str]:
        return list(self._available)

    # ------------------------------------------------------------------
    # Prediction helpers
    # ------------------------------------------------------------------

    def predict_rf(self, X_scaled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (predictions, probabilities) for shape (n, n_features)."""
        preds = self.rf.predict(X_scaled)
        probs = self.rf.predict_proba(X_scaled)[:, 1]
        return preds, probs

    def predict_xgb(self, X_scaled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        preds = self.xgb.predict(X_scaled)
        probs = self.xgb.predict_proba(X_scaled)[:, 1]
        return preds, probs

    def predict_lstm(self, X_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """X_seq shape: (n_sequences, window_size, n_features)."""
        tensor = torch.FloatTensor(X_seq).to(self.device)
        with torch.no_grad():
            probs = self.lstm(tensor).cpu().numpy().flatten()
        preds = (probs > 0.5).astype(int)
        return preds, probs

    def predict_tft(self, X_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run TFT inference on sliding-window sequences.
        X_seq shape: (n_sequences, window_size, n_features)."""
        from pytorch_forecasting import TimeSeriesDataSet
        from pytorch_forecasting.data import NaNLabelEncoder

        n_seq = X_seq.shape[0]
        ws = X_seq.shape[1]
        nf = X_seq.shape[2]
        me = ws - 1
        fcols = [f"feature_{i}" for i in range(nf)]

        # Build DataFrame in the same format used during training
        rows = []
        for s in range(n_seq):
            for t in range(ws):
                row = {"time_idx": t, "group_id": str(s), "target": 0}
                for j in range(nf):
                    row[f"feature_{j}"] = float(X_seq[s, t, j])
                rows.append(row)
        df = pd.DataFrame(rows)

        pred_ds = TimeSeriesDataSet.from_dataset(
            self._tft_dataset, df, predict=True, stop_randomization=True
        )
        dl = pred_ds.to_dataloader(train=False, batch_size=128, num_workers=0)

        all_probs = []
        self.tft.eval()
        with torch.no_grad():
            for batch in dl:
                x, _ = batch
                # Move tensors to device
                x = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                     for k, v in x.items()} if isinstance(x, dict) else x.to(self.device)
                out = self.tft(x)
                # output_size=2 → class probabilities; take class-1 prob
                pred_out = out["prediction"]
                if pred_out.dim() == 3:  # (batch, prediction_length, output_size)
                    probs = torch.softmax(pred_out[:, -1, :], dim=-1)[:, 1]
                elif pred_out.dim() == 2:  # (batch, output_size)
                    probs = torch.softmax(pred_out, dim=-1)[:, 1]
                else:
                    probs = pred_out.flatten()
                all_probs.extend(probs.cpu().numpy().tolist())

        probs = np.array(all_probs)
        preds = (probs > 0.5).astype(int)
        return preds, probs

    # ------------------------------------------------------------------
    # Ensemble prediction
    # ------------------------------------------------------------------

    def predict_all(
        self,
        X_scaled: np.ndarray,
        X_seq: Optional[np.ndarray] = None,
    ) -> Dict:
        """Run all available models and return a unified result dict.

        Parameters
        ----------
        X_scaled : (n_samples, n_features) — for RF & XGBoost
        X_seq    : (n_sequences, window_size, n_features) — for LSTM/TFT
                   May be None if not enough rows for a full window.
        """
        results: Dict = {}
        votes: List[np.ndarray] = []
        confs: List[np.ndarray] = []
        n = X_scaled.shape[0]

        # --- tabular models (operate on every sample) ---
        if self.rf is not None:
            p, c = self.predict_rf(X_scaled)
            results["rf_prediction"] = p.tolist()
            results["rf_confidence"] = c.tolist()
            votes.append(p)
            confs.append(c)

        if self.xgb is not None:
            p, c = self.predict_xgb(X_scaled)
            results["xgb_prediction"] = p.tolist()
            results["xgb_confidence"] = c.tolist()
            votes.append(p)
            confs.append(c)

        # --- sequence models (may produce fewer outputs) ---
        if self.lstm is not None and X_seq is not None and len(X_seq) > 0:
            p, c = self.predict_lstm(X_seq)
            results["lstm_prediction"] = p.tolist()
            results["lstm_confidence"] = c.tolist()
            # Align to n by padding front with 0
            if len(p) < n:
                pad = np.zeros(n - len(p), dtype=int)
                p = np.concatenate([pad, p])
                c = np.concatenate([np.full(n - len(c), 0.5), c])
            votes.append(p[:n])
            confs.append(c[:n])

        # TFT (sequence model)
        if self.tft is not None and X_seq is not None and len(X_seq) > 0:
            try:
                p, c = self.predict_tft(X_seq)
                results["tft_prediction"] = p.tolist()
                results["tft_confidence"] = c.tolist()
                if len(p) < n:
                    pad = np.zeros(n - len(p), dtype=int)
                    p = np.concatenate([pad, p])
                    c = np.concatenate([np.full(n - len(c), 0.5), c])
                votes.append(p[:n])
                confs.append(c[:n])
            except Exception as e:
                logger.warning("TFT inference failed: %s", e)
                results["tft_prediction"] = None
                results["tft_confidence"] = None
        elif "tft" in self._available:
            results["tft_prediction"] = None
            results["tft_confidence"] = None

        # --- ensemble (majority vote) ---
        if votes:
            vote_stack = np.stack(votes, axis=0)  # (n_models, n)
            conf_stack = np.stack(confs, axis=0)
            majority = (vote_stack.sum(axis=0) >= (len(votes) / 2)).astype(int)
            avg_conf = conf_stack.mean(axis=0)
            results["final_prediction"] = majority.tolist()
            results["confidence"] = avg_conf.tolist()
        else:
            results["final_prediction"] = [0] * n
            results["confidence"] = [0.5] * n

        return results
