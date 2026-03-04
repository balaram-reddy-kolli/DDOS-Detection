# Project Summary — DDoS Detection & Severity Prediction System

## Overview

This project implements an **end-to-end DDoS (Distributed Denial of Service) attack detection and severity prediction system** using deep learning and ensemble machine learning models. It is built around the **CIC-DDoS2019** dataset from the Canadian Institute for Cybersecurity and consists of two major components:

1. **Research / Training Pipeline** — A Jupyter notebook and supporting code for training and evaluating a Temporal Fusion Transformer (TFT) alongside baseline models, with built-in explainability (XAI).
2. **Production System (`ddos-system/`)** — A deployable web application with a FastAPI backend and Streamlit frontend that serves real-time DDoS predictions using multiple models and GenAI-powered severity assessment.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          System Architecture                            │
│                                                                          │
│   User ──► Streamlit Frontend ──► FastAPI Backend                        │
│                                      │                                   │
│                         ┌────────────┼────────────┐                      │
│                         ▼            ▼            ▼                      │
│                  Preprocessing   ML Models    GenAI Module               │
│                  (scaler,        (RF, XGB,    (OpenAI /                  │
│                   feature        LSTM, TFT)    Gemini /                  │
│                   alignment)        │          rule-based)               │
│                         │           │            │                       │
│                         └───────────┼────────────┘                      │
│                                     ▼                                    │
│                           Ensemble Voting                                │
│                           + Severity Assessment                          │
│                                     ▼                                    │
│                           Response to Frontend                           │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Dataset

**CIC-DDoS2019** — A benchmark dataset for DDoS detection research.

| Property | Value |
|----------|-------|
| Source | Canadian Institute for Cybersecurity |
| Task | Binary classification (Benign vs Attack) |
| Features used | **77** network flow features |
| Benign samples | ~56,863 (~15%) |
| Attack samples | ~320,000+ (~85%) |
| File | `cicddos2019_dataset.csv` |

Features span packet lengths, flow rates, inter-arrival times, TCP flags, bulk statistics, subflow statistics, window sizes, and active/idle metrics. Non-numeric identifiers (IPs, ports, timestamps) are removed during preprocessing.

---

## Models

Four models are trained and served via an ensemble (majority voting):

| Model | Type | Input Shape | Key Details |
|-------|------|-------------|-------------|
| **Random Forest** | Ensemble (scikit-learn) | Tabular `(n, 77)` | 100 estimators, balanced class weights |
| **XGBoost** | Gradient Boosting | Tabular `(n, 77)` | 100 estimators, `scale_pos_weight` for imbalance |
| **LSTM** | Bidirectional LSTM (PyTorch) | Sequence `(n, 10, 77)` | 2 layers, 64 hidden units, dropout 0.2 |
| **TFT** | Temporal Fusion Transformer (PyTorch Forecasting) | Sequence `(n, 10, 77)` | 32 hidden, 4 attention heads, CrossEntropy loss |

### Temporal Fusion Transformer (TFT) — Core Research Contribution

The TFT uses a sliding window of **T=10** time steps and includes:

- **Variable Selection Network (VSN)** — Learns per-feature importance scores automatically.
- **Gated Residual Networks (GRN)** — Non-linear feature transformations with gating.
- **LSTM Encoder** — Captures temporal dependencies across the window.
- **Interpretable Multi-Head Attention** — 4 heads providing temporal attention weights for explainability.

### Reported Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **TFT** | 0.9912 | 0.9923 | 0.9956 | 0.9939 | 0.9987 |
| XGBoost | 0.9845 | 0.9867 | 0.9912 | 0.9889 | 0.9954 |
| Random Forest | 0.9789 | 0.9812 | 0.9878 | 0.9845 | 0.9923 |
| LSTM | 0.9756 | 0.9789 | 0.9834 | 0.9811 | 0.9901 |

---

## Project Structure

```
DDOS/
├── cicddos2019_dataset.csv          # Raw dataset
├── ddos_detection_colab.ipynb       # Research notebook (training + evaluation)
├── requirements.txt                 # Research dependencies (PyTorch, SHAP, etc.)
├── README.md                        # Full research documentation
│
├── ddos_model_artifacts/            # Pre-trained model weights
│   ├── features.json                #   Feature names, count (77), window size (10)
│   ├── lstm.pt                      #   BiLSTM state dict
│   ├── tft.pt                       #   TFT state dict
│   └── tft_params.json              #   TFT hyperparameters for reconstruction
│
└── ddos-system/                     # Production web application
    ├── export_models.py             # Training script → exports all artifacts
    ├── requirements.txt             # System dependencies (FastAPI, Streamlit, etc.)
    ├── README.md                    # System documentation
    │
    ├── artifacts/                   # Exported model artifacts (after running export)
    │   ├── rf.pkl                   #   Random Forest (joblib)
    │   ├── xgb.pkl                  #   XGBoost (joblib)
    │   ├── lstm.pt                  #   BiLSTM weights
    │   ├── tft.pt                   #   TFT weights
    │   ├── scaler.pkl               #   StandardScaler (fitted on training data)
    │   ├── features.json            #   Feature metadata
    │   └── tft_params.json          #   TFT reconstruction parameters
    │
    ├── backend/
    │   ├── main.py                  # FastAPI app (endpoints, lifespan, schemas)
    │   ├── inference.py             # Model loading & prediction (ModelRegistry)
    │   ├── preprocess.py            # Feature alignment, scaling, sequence building
    │   └── genai.py                 # Severity prediction (LLM + rule-based fallback)
    │
    └── frontend/
        └── app.py                   # Streamlit multi-page UI (4 pages)
```

---

## Backend (FastAPI)

The backend (`backend/main.py`) exposes a REST API at `localhost:8000`:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System status, loaded models, GenAI availability |
| `GET` | `/models` | Feature metadata and available model list |
| `POST` | `/predict` | Single-instance prediction (JSON feature dict) |
| `POST` | `/predict_batch` | CSV file upload → per-row predictions |
| `POST` | `/analyze` | Deep LLM-powered attack analysis (MITRE mapping, playbook) |

### Prediction Flow

1. **Preprocessing** — Validate and align features to training order, apply `StandardScaler`, build sliding-window sequences for LSTM/TFT.
2. **Inference** — Run all loaded models (RF, XGBoost, LSTM, TFT) independently.
3. **Ensemble** — Majority voting across model predictions → final label + confidence.
4. **Severity Assessment** — For detected attacks, call the GenAI module (or rule-based fallback) to classify severity as Critical / High / Medium / Low with attack type, explanation, and mitigation suggestions.

### GenAI Severity Module

- **Providers**: OpenAI (`gpt-4o-mini`) or Google Gemini (`gemini-1.5-flash`).
- **Fallback**: If no API key is set, a fully functional **rule-based heuristic** runs instead, using z-score deviation analysis to assign severity levels.
- **Deep Analysis** (`/analyze`): Produces MITRE ATT&CK mapping, incident response playbook, IOC indicators, kill chain phase, risk timeline, and executive summary.

---

## Frontend (Streamlit)

A multi-page Streamlit app (`frontend/app.py`) running at `localhost:8501`:

| Page | Description |
|------|-------------|
| **Dashboard** | System overview, health status, model info, architecture diagram |
| **Single Prediction** | Manual feature entry, CSV paste, CSV upload, or pre-loaded examples (attack/benign) |
| **Batch Prediction** | Upload a CSV file → table of predictions with severity labels, downloadable results |
| **Analytics** | Distribution charts, model comparison, severity analysis visualizations (Plotly) |

---

## How to Run

### 1. Install Dependencies

```bash
cd ddos-system
pip install -r requirements.txt
```

### 2. Export Model Artifacts (one-time)

```bash
python export_models.py --data ../cicddos2019_dataset.csv --outdir artifacts
```

Add `--skip-tft` to skip TFT training (~10 min saving).

### 3. Start Backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Start Frontend

```bash
streamlit run frontend/app.py
```

### 5. (Optional) Enable GenAI Severity

```bash
set OPENAI_API_KEY=sk-...
```

---

## Key Technologies

| Category | Technologies |
|----------|-------------|
| Deep Learning | PyTorch, PyTorch Lightning, PyTorch Forecasting |
| ML | scikit-learn, XGBoost |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit, Plotly |
| GenAI | OpenAI API, Google Generative AI |
| Explainability | SHAP, Captum, TFT attention weights |
| Data | Pandas, NumPy, SciPy |

---

## Explainability Features

- **Variable Selection Network (VSN)** — Automatic feature importance ranking during TFT training.
- **Multi-Head Attention Visualization** — Shows which time steps the model attends to for each prediction.
- **SHAP Integration** — Post-hoc explanation support for tree-based models.
- **Ablation Studies** — Quantified contribution of each TFT component (VSN, attention, head count, hidden size).

---

## Summary

This project bridges **academic research** (TFT-based explainable DDoS detection) with a **production-ready system** (multi-model ensemble + GenAI severity analysis). It demonstrates state-of-the-art detection performance (F1 = 0.9939) on the CIC-DDoS2019 benchmark while providing interpretable predictions through attention mechanisms and feature importance, making it suitable for real-world deployment in security operations centers.
