"""
Preprocessing pipeline for the DDoS detection backend.
Loads saved scaler + feature metadata and applies identical transforms
used during training.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd


class Preprocessor:
    """Stateless preprocessor that wraps the saved StandardScaler and
    feature ordering from the training pipeline."""

    def __init__(self, artifacts_dir: str = "artifacts"):
        artifacts = Path(artifacts_dir)

        # Load feature metadata
        with open(artifacts / "features.json") as f:
            meta = json.load(f)
        self.feature_names: List[str] = meta["feature_names"]
        self.n_features: int = meta["n_features"]
        self.window_size: int = meta["window_size"]

        # Load scaler
        self.scaler = joblib.load(artifacts / "scaler.pkl")

    # ------------------------------------------------------------------
    # Single-instance preprocessing
    # ------------------------------------------------------------------

    def validate_features(self, features: Dict[str, float]) -> np.ndarray:
        """Accept a dict of {feature_name: value} and return an ordered
        1-D numpy array aligned to the training feature order.
        Missing features are filled with 0 (median-imputed during training)."""
        arr = np.zeros(self.n_features, dtype=np.float64)
        for i, name in enumerate(self.feature_names):
            if name in features:
                val = features[name]
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    val = 0.0
                arr[i] = val
        return arr

    def scale(self, X: np.ndarray) -> np.ndarray:
        """Scale already-aligned feature vectors using the saved StandardScaler.
        X can be (n_features,) or (n_samples, n_features)."""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.scaler.transform(X)

    def preprocess_single(self, features: Dict[str, float]) -> np.ndarray:
        """Full pipeline: validate → align → scale.  Returns (1, n_features)."""
        arr = self.validate_features(features)
        return self.scale(arr)

    # ------------------------------------------------------------------
    # Batch preprocessing (from CSV / DataFrame)
    # ------------------------------------------------------------------

    def preprocess_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """Accepts a DataFrame (e.g. from uploaded CSV) and returns
        a scaled numpy array (n_samples, n_features)."""
        # Keep only known features in training order
        missing = [c for c in self.feature_names if c not in df.columns]
        for c in missing:
            df[c] = 0.0
        df = df[self.feature_names]

        # Replace inf / NaN
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return self.scale(df.values)

    # ------------------------------------------------------------------
    # Sequence helpers (for LSTM / TFT)
    # ------------------------------------------------------------------

    def make_sequences(self, X_scaled: np.ndarray) -> np.ndarray:
        """Build sliding-window sequences of shape
        (n_sequences, window_size, n_features)."""
        if len(X_scaled) < self.window_size:
            # Pad with first row repeated
            pad = np.tile(X_scaled[0], (self.window_size - len(X_scaled), 1))
            X_scaled = np.vstack([pad, X_scaled])
        seqs = []
        for i in range(len(X_scaled) - self.window_size + 1):
            seqs.append(X_scaled[i : i + self.window_size])
        return np.array(seqs)
