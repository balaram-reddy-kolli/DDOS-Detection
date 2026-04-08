"""Minimal TFT loader/predictor compatible with ddos-system artifacts.

This mirrors the logic in ddos-system/backend/inference.py:
- reconstruct a dummy TimeSeriesDataSet
- instantiate TemporalFusionTransformer.from_dataset with saved params
- load tft.pt state_dict
- build a prediction DataFrame from X_seq
- run forward pass and return class-1 probabilities

Kept as a small standalone module so paper/reproduce_metrics.py stays readable.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _load_tft(artifacts_dir: Path, device: torch.device):
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data import NaNLabelEncoder
    from pytorch_forecasting.metrics import CrossEntropy

    with open(artifacts_dir / "features.json", "r") as f:
        meta = json.load(f)
    ws = int(meta["window_size"])
    nf = int(meta["n_features"])

    with open(artifacts_dir / "tft_params.json", "r") as f:
        params = json.load(f)

    me = int(params.get("max_encoder_length", ws - 1))
    mp = int(params.get("max_prediction_length", 1))
    fcols = [f"feature_{i}" for i in range(nf)]

    # Dummy dataset for from_dataset()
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
        learning_rate=float(params.get("learning_rate", 0.001)),
        hidden_size=int(params.get("hidden_size", 32)),
        attention_head_size=int(params.get("attention_head_size", 4)),
        dropout=float(params.get("dropout", 0.1)),
        hidden_continuous_size=int(params.get("hidden_continuous_size", 16)),
        output_size=int(params.get("output_size", 2)),
        loss=CrossEntropy(),
    )

    state = torch.load(artifacts_dir / "tft.pt", map_location=device, weights_only=False)
    tft.load_state_dict(state)
    tft.eval()
    tft.to(device)

    return tft, dummy_ds


def load_tft_and_predict(artifacts_dir: str | Path, X_seq: np.ndarray, batch_size: int = 128) -> np.ndarray:
    """Return class-1 probabilities for each sequence in X_seq.

    Parameters
    ----------
    artifacts_dir : path to ddos-system/artifacts
    X_seq         : (n_seq, window_size, n_features) float array
    """
    artifacts_dir = Path(artifacts_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tft, base_ds = _load_tft(artifacts_dir, device)

    from pytorch_forecasting import TimeSeriesDataSet

    n_seq, ws, nf = X_seq.shape
    rows = []
    for s in range(n_seq):
        for t in range(ws):
            row = {"time_idx": t, "group_id": str(s), "target": 0}
            for j in range(nf):
                row[f"feature_{j}"] = float(X_seq[s, t, j])
            rows.append(row)
    df = pd.DataFrame(rows)

    pred_ds = TimeSeriesDataSet.from_dataset(base_ds, df, predict=True, stop_randomization=True)
    dl = pred_ds.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

    probs_all: list[float] = []
    with torch.no_grad():
        for batch in dl:
            x, _ = batch
            if isinstance(x, dict):
                x = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in x.items()}
            else:
                x = x.to(device)

            out = tft(x)
            pred_out = out["prediction"]

            # output_size=2
            if pred_out.dim() == 3:
                p = torch.softmax(pred_out[:, -1, :], dim=-1)[:, 1]
            else:
                p = torch.softmax(pred_out, dim=-1)[:, 1]
            probs_all.extend(p.detach().cpu().numpy().tolist())

    return np.asarray(probs_all, dtype=np.float32)
