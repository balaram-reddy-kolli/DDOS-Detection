"""
Model Artifact Export Script
============================
Trains all models (RF, XGBoost, LSTM, TFT) on the CIC-DDoS2019 dataset
and exports serialized artifacts for production serving.

Usage:
    python export_models.py --data path/to/cicddos2019_dataset.csv
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IDENTIFIER_COLUMNS = [
    "Flow ID", "Source IP", "Destination IP", "Source Port",
    "Destination Port", "Timestamp", "SimillarHTTP", "Unnamed: 0",
    "Src IP", "Dst IP", "Src Port", "Dst Port", "Label",
]
LABEL_COLUMN = "Class"
TEST_SIZE = 0.2
VAL_SIZE = 0.1
RANDOM_STATE = 42
WINDOW_SIZE = 10

# ---------------------------------------------------------------------------
# LSTM definition (must match notebook exactly)
# ---------------------------------------------------------------------------

class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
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

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h_forward = h_n[-2, :, :]
        h_backward = h_n[-1, :, :]
        hidden = torch.cat([h_forward, h_backward], dim=1)
        return self.classifier(hidden)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def create_sequences(X, y, window_size):
    X_seq, y_seq = [], []
    for i in range(len(X) - window_size + 1):
        X_seq.append(X[i : i + window_size])
        y_seq.append(y[i + window_size - 1])
    return np.array(X_seq), np.array(y_seq)


def load_and_preprocess(data_path: str, max_samples=None):
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path, low_memory=False)
    print(f"  Loaded {len(df):,} rows, {df.shape[1]} columns")

    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=RANDOM_STATE)
        print(f"  Sampled down to {len(df):,} rows")

    y = df[LABEL_COLUMN].copy()
    X = df.drop(columns=[LABEL_COLUMN])

    cols_to_remove = [c for c in IDENTIFIER_COLUMNS if c in X.columns]
    if cols_to_remove:
        X = X.drop(columns=cols_to_remove)

    X = X.select_dtypes(include=["number"])
    X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median())

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    benign_labels = ["BENIGN", "Benign", "benign", "Normal", "normal"]
    for bl in benign_labels:
        if bl in le.classes_:
            idx = np.where(le.classes_ == bl)[0][0]
            if idx != 0:
                y_enc = 1 - y_enc
            break

    feature_names = list(X.columns)
    return X.values, y_enc, feature_names


# ---------------------------------------------------------------------------
# Main export
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Export DDoS model artifacts")
    parser.add_argument("--data", type=str, default="../cicddos2019_dataset.csv",
                        help="Path to CIC-DDoS2019 CSV")
    parser.add_argument("--outdir", type=str, default="artifacts",
                        help="Output directory for artifacts")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max training samples (None=all)")
    parser.add_argument("--skip-tft", action="store_true",
                        help="Skip TFT training (saves time)")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ----- Load data ----------------------------------------------------------
    X, y, feature_names = load_and_preprocess(args.data, args.max_samples)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=y_train
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # Save scaler + feature metadata
    joblib.dump(scaler, outdir / "scaler.pkl")
    with open(outdir / "features.json", "w") as f:
        json.dump({
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "window_size": WINDOW_SIZE,
        }, f, indent=2)
    print("Saved scaler.pkl and features.json")

    # ----- Random Forest ------------------------------------------------------
    print("\n--- Training Random Forest ---")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=20, class_weight="balanced",
        n_jobs=-1, random_state=RANDOM_STATE,
    )
    rf.fit(X_train_s, y_train)
    rf_time = time.time() - t0
    rf_f1 = f1_score(y_test, rf.predict(X_test_s))
    joblib.dump(rf, outdir / "rf.pkl")
    print(f"  F1={rf_f1:.4f}, time={rf_time:.1f}s  -> rf.pkl")

    # ----- XGBoost ------------------------------------------------------------
    print("\n--- Training XGBoost ---")
    t0 = time.time()
    spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb_model = xgb.XGBClassifier(
        n_estimators=100, max_depth=8, learning_rate=0.1,
        scale_pos_weight=spw, tree_method="hist", n_jobs=-1,
        random_state=RANDOM_STATE, eval_metric="logloss",
        use_label_encoder=False,
    )
    xgb_model.fit(X_train_s, y_train,
                  eval_set=[(X_val_s, y_val)], verbose=False)
    xgb_time = time.time() - t0
    xgb_f1 = f1_score(y_test, xgb_model.predict(X_test_s))
    joblib.dump(xgb_model, outdir / "xgb.pkl")
    print(f"  F1={xgb_f1:.4f}, time={xgb_time:.1f}s  -> xgb.pkl")

    # ----- LSTM ---------------------------------------------------------------
    print("\n--- Training LSTM ---")
    X_train_seq, y_train_seq = create_sequences(X_train_s, y_train, WINDOW_SIZE)
    X_val_seq, y_val_seq = create_sequences(X_val_s, y_val, WINDOW_SIZE)
    X_test_seq, y_test_seq = create_sequences(X_test_s, y_test, WINDOW_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm = LSTMClassifier(input_size=X_train_seq.shape[2]).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(lstm.parameters(), lr=0.001)

    train_dl = DataLoader(
        TensorDataset(torch.FloatTensor(X_train_seq),
                       torch.FloatTensor(y_train_seq).unsqueeze(1)),
        batch_size=256, shuffle=True,
    )

    t0 = time.time()
    lstm.train()
    for epoch in range(20):
        total_loss = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = lstm(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/20  loss={total_loss/len(train_dl):.4f}")
    lstm_time = time.time() - t0

    # evaluate
    lstm.eval()
    test_dl = DataLoader(
        TensorDataset(torch.FloatTensor(X_test_seq),
                       torch.FloatTensor(y_test_seq).unsqueeze(1)),
        batch_size=256,
    )
    preds = []
    with torch.no_grad():
        for xb, _ in test_dl:
            out = lstm(xb.to(device)).cpu().numpy().flatten()
            preds.extend((out > 0.5).astype(int))
    lstm_f1 = f1_score(y_test_seq, preds)
    torch.save(lstm.state_dict(), outdir / "lstm.pt")
    print(f"  F1={lstm_f1:.4f}, time={lstm_time:.1f}s  -> lstm.pt")

    # ----- TFT (optional) -----------------------------------------------------
    if not args.skip_tft:
        print("\n--- Training TFT ---")
        try:
            from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
            from pytorch_forecasting.metrics import CrossEntropy
            from pytorch_forecasting.data import NaNLabelEncoder

            try:
                import lightning.pytorch as lpl
                from lightning.pytorch.callbacks import EarlyStopping as ES
                PL = lpl
            except Exception:
                import pytorch_lightning as ppl
                from pytorch_lightning.callbacks import EarlyStopping as ES
                PL = ppl

            def prepare_tft_df(X_scaled, y_arr, ws):
                n_seq = len(X_scaled) - ws + 1
                nf = X_scaled.shape[1]
                seq_idx = np.arange(n_seq)
                time_idx = np.arange(ws)
                sg, tg = np.meshgrid(seq_idx, time_idx, indexing="ij")
                sf, tf = sg.ravel(), tg.ravel()
                src = sf + tf
                feats = X_scaled[src]
                df = pd.DataFrame(feats, columns=[f"feature_{i}" for i in range(nf)])
                df["time_idx"] = tf.astype(int)
                df["group_id"] = sf.astype(str)
                df["target"] = y_arr[sf + ws - 1].astype(int)
                return df

            tft_train_df = prepare_tft_df(X_train_s, y_train, WINDOW_SIZE)
            tft_val_df = prepare_tft_df(X_val_s, y_val, WINDOW_SIZE)

            fcols = [c for c in tft_train_df.columns if c.startswith("feature_")]
            me = WINDOW_SIZE - 1

            training_ds = TimeSeriesDataSet(
                tft_train_df, time_idx="time_idx", target="target",
                group_ids=["group_id"], max_encoder_length=me,
                max_prediction_length=1, min_encoder_length=me,
                time_varying_unknown_reals=fcols,
                target_normalizer=NaNLabelEncoder(),
                allow_missing_timesteps=False,
            )
            val_ds = TimeSeriesDataSet.from_dataset(
                training_ds, tft_val_df, predict=False, stop_randomization=True
            )
            train_loader = training_ds.to_dataloader(train=True, batch_size=128,
                                                      num_workers=0, shuffle=True)
            val_loader = val_ds.to_dataloader(train=False, batch_size=128, num_workers=0)

            tft = TemporalFusionTransformer.from_dataset(
                training_ds, learning_rate=0.001, hidden_size=32,
                attention_head_size=4, dropout=0.1,
                hidden_continuous_size=16, output_size=2,
                loss=CrossEntropy(), log_interval=10,
                reduce_on_plateau_patience=4,
            )

            trainer = PL.Trainer(
                max_epochs=10, accelerator="auto", devices=1,
                gradient_clip_val=0.1,
                callbacks=[ES(monitor="val_loss", patience=5, mode="min")],
                logger=False, enable_progress_bar=True,
            )
            t0 = time.time()
            trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)
            tft_time = time.time() - t0

            torch.save(tft.state_dict(), outdir / "tft.pt")

            # Also save TFT dataset params for reconstruction
            tft_params = {
                "hidden_size": 32,
                "attention_head_size": 4,
                "dropout": 0.1,
                "hidden_continuous_size": 16,
                "output_size": 2,
                "learning_rate": 0.001,
                "max_encoder_length": me,
                "max_prediction_length": 1,
            }
            with open(outdir / "tft_params.json", "w") as f:
                json.dump(tft_params, f, indent=2)
            print(f"  time={tft_time:.1f}s  -> tft.pt + tft_params.json")

        except Exception as e:
            print(f"  TFT training failed: {e}")
            print("  Continuing without TFT artifact.")
    else:
        print("\n--- Skipping TFT (--skip-tft) ---")

    # ----- Summary ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXPORT COMPLETE")
    print("=" * 60)
    for f in sorted(outdir.iterdir()):
        sz = f.stat().st_size
        print(f"  {f.name:25s}  {sz/1024:.1f} KB")
    print(f"\nArtifacts saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
