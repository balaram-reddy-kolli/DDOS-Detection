"""Reproduce metrics for the trained artifacts in ddos-system/artifacts.

This script is meant to back up the numbers you report in the paper.
It follows the same preprocessing logic used by ddos-system/export_models.py:
- drops identifier columns if present
- keeps numeric features
- replaces inf/-inf and fills NaNs with column median
- label-encodes the 'Class' column (Benign -> 0, Attack -> 1)
- applies the saved StandardScaler
- evaluates RF/XGB on aligned samples
- evaluates LSTM/TFT on sliding-window sequences (T=window_size)

Run:
  python paper/reproduce_metrics.py --data cicddos2019_dataset.csv --artifacts ddos-system/artifacts

Notes:
- This can take time/memory depending on your machine.
- If your conference requires exact reproducibility, keep the RANDOM_STATE fixed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1
LABEL_COLUMN = "Class"

IDENTIFIER_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Source Port",
    "Destination Port",
    "Timestamp",
    "SimillarHTTP",
    "Unnamed: 0",
    "Src IP",
    "Dst IP",
    "Src Port",
    "Dst Port",
    "Label",
]


class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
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


def create_sequences(X: np.ndarray, y: np.ndarray, window_size: int):
    X_seq, y_seq = [], []
    for i in range(len(X) - window_size + 1):
        X_seq.append(X[i : i + window_size])
        y_seq.append(y[i + window_size - 1])
    return np.asarray(X_seq), np.asarray(y_seq)


def load_and_preprocess_csv(data_path: Path):
    df = pd.read_csv(data_path, low_memory=False)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Expected label column '{LABEL_COLUMN}' in CSV")

    y = df[LABEL_COLUMN].copy()
    X = df.drop(columns=[LABEL_COLUMN])

    cols_to_remove = [c for c in IDENTIFIER_COLUMNS if c in X.columns]
    if cols_to_remove:
        X = X.drop(columns=cols_to_remove)

    X = X.select_dtypes(include=["number"])
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Ensure benign is 0 if dataset uses strings like 'Benign'
    benign_labels = ["BENIGN", "Benign", "benign", "Normal", "normal"]
    for bl in benign_labels:
        if bl in le.classes_:
            idx = np.where(le.classes_ == bl)[0][0]
            if idx != 0:
                y_enc = 1 - y_enc
            break

    return X.values.astype(np.float32), y_enc.astype(int)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None):
    out = {
        "acc": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        try:
            out["auc"] = roc_auc_score(y_true, y_prob)
        except Exception:
            out["auc"] = float("nan")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="cicddos2019_dataset.csv")
    p.add_argument("--artifacts", type=str, default="ddos-system/artifacts")
    args = p.parse_args()

    data_path = Path(args.data)
    artifacts = Path(args.artifacts)

    with open(artifacts / "features.json", "r") as f:
        meta = json.load(f)
    window_size = int(meta["window_size"])

    print(f"Loading data: {data_path}")
    X, y = load_and_preprocess_csv(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=y_train
    )

    scaler = joblib.load(artifacts / "scaler.pkl")
    X_test_s = scaler.transform(X_test).astype(np.float32)

    # Align all models on the same subset (drop first window_size-1 samples)
    start = window_size - 1
    X_test_s_aligned = X_test_s[start:]
    y_test_aligned = y_test[start:]

    results = {}

    # RF
    rf = joblib.load(artifacts / "rf.pkl")
    rf_prob = rf.predict_proba(X_test_s_aligned)[:, 1]
    rf_pred = (rf_prob > 0.5).astype(int)
    results["rf"] = metrics(y_test_aligned, rf_pred, rf_prob)

    # XGB
    xgb = joblib.load(artifacts / "xgb.pkl")
    xgb_prob = xgb.predict_proba(X_test_s_aligned)[:, 1]
    xgb_pred = (xgb_prob > 0.5).astype(int)
    results["xgb"] = metrics(y_test_aligned, xgb_pred, xgb_prob)

    # Sequences
    X_seq, y_seq = create_sequences(X_test_s, y_test, window_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # LSTM
    lstm = LSTMClassifier(input_size=X_seq.shape[2]).to(device)
    lstm.load_state_dict(torch.load(artifacts / "lstm.pt", map_location=device, weights_only=True))
    lstm.eval()
    with torch.no_grad():
        lstm_prob = lstm(torch.from_numpy(X_seq).to(device)).detach().cpu().numpy().reshape(-1)
    lstm_pred = (lstm_prob > 0.5).astype(int)
    results["lstm"] = metrics(y_seq, lstm_pred, lstm_prob)

    # TFT
    # We reuse the backend loader so we don't re-implement the dataset reconstruction.
    from ddos_system_tft_loader import load_tft_and_predict

    tft_prob = load_tft_and_predict(
        artifacts_dir=artifacts,
        X_seq=X_seq,
    )
    tft_pred = (tft_prob > 0.5).astype(int)
    results["tft"] = metrics(y_seq, tft_pred, tft_prob)

    # Ensemble
    vote_stack = np.stack([rf_pred, xgb_pred, lstm_pred, tft_pred], axis=0)
    ens_pred = (vote_stack.sum(axis=0) >= 2).astype(int)
    ens_prob = (rf_prob + xgb_prob + lstm_prob + tft_prob) / 4.0
    results["ensemble"] = metrics(y_seq, ens_pred, ens_prob)

    print("\n=== Metrics (aligned subset / sequence labels) ===")
    for k, v in results.items():
        print(f"{k:8s} acc={v['acc']:.4f} prec={v['precision']:.4f} rec={v['recall']:.4f} f1={v['f1']:.4f} auc={v.get('auc', float('nan')):.4f}")


if __name__ == "__main__":
    main()
