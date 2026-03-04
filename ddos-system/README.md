# DDoS Detection & Severity Prediction System

An end-to-end intelligent DDoS detection system with multi-model ML inference and GenAI-based severity assessment, built on the **CIC-DDoS2019** dataset.

## Architecture

```
User → Streamlit Frontend → FastAPI Backend → ML Models (RF, XGBoost, LSTM, TFT)
                                            → GenAI Severity Module
                                            → Prediction + Severity Response
```

## Quick Start

### 1. Install dependencies

```bash
cd ddos-system
pip install -r requirements.txt
```

### 2. Export model artifacts (one-time)

```bash
python export_models.py --data ../cicddos2019_dataset.csv --outdir artifacts
```

This trains all models and saves them into `artifacts/`:

| File | Description |
|------|-------------|
| `rf.pkl` | Random Forest (scikit-learn) |
| `xgb.pkl` | XGBoost classifier |
| `lstm.pt` | Bidirectional LSTM (PyTorch) |
| `tft.pt` | Temporal Fusion Transformer (PyTorch) |
| `scaler.pkl` | StandardScaler fitted on training data |
| `features.json` | Feature names, count, and window size |

Add `--skip-tft` to skip TFT training (saves ~10 min).

### 3. Start the backend API

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at **http://localhost:8000/docs**

### 4. Start the frontend

```bash
streamlit run frontend/app.py
```

Opens at **http://localhost:8501**

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | System status + loaded models |
| `GET` | `/models` | Feature metadata + model list |
| `POST` | `/predict` | Single-instance prediction |
| `POST` | `/predict_batch` | CSV batch prediction |

### Single Prediction — Request

```json
{
  "features": {
    "Flow Duration": 123456,
    "Total Fwd Packets": 42,
    ...
  }
}
```

### Single Prediction — Response

```json
{
  "rf_prediction": 1,
  "xgb_prediction": 1,
  "lstm_prediction": 1,
  "final_prediction": 1,
  "confidence": 0.94,
  "label": "Attack",
  "severity": "High",
  "severity_details": {
    "attack_type": "SYN Flood",
    "risk_score": 0.82,
    "explanation": "...",
    "mitigation": "..."
  }
}
```

## Frontend Pages

| Page | Description |
|------|-------------|
| **Dashboard** | System overview, model info, architecture |
| **Single Prediction** | Manual feature entry with result cards |
| **Batch Prediction** | CSV upload → prediction table + download |
| **Analytics** | Distribution charts, model comparison, severity analysis |

## GenAI Severity Module

The system uses OpenAI GPT (or Google Gemini) for severity assessment of detected attacks. Set the API key via environment variable:

```bash
set OPENAI_API_KEY=sk-...
```

If no API key is set, the system automatically falls back to a **rule-based heuristic** that still produces severity levels (Critical / High / Medium / Low) based on feature deviation analysis.

## Project Structure

```
ddos-system/
├── backend/
│   ├── main.py          # FastAPI application
│   ├── inference.py      # Model loading & prediction
│   ├── preprocess.py     # Feature alignment & scaling
│   ├── genai.py          # Severity prediction (GenAI + fallback)
│   └── __init__.py
├── frontend/
│   └── app.py            # Streamlit multi-page UI
├── artifacts/            # Saved model artifacts (after export)
├── export_models.py      # Training & artifact export script
├── requirements.txt
└── README.md
```

## Models

| Model | Type | Input | Notes |
|-------|------|-------|-------|
| Random Forest | Ensemble | Tabular | 100 estimators, balanced class weights |
| XGBoost | Gradient Boosting | Tabular | 100 estimators, scale_pos_weight |
| LSTM | BiLSTM (PyTorch) | Sequence (w=10) | 2 layers, 64 hidden, bidirectional |
| TFT | Transformer (PyTorch) | Sequence (w=10) | CrossEntropy loss, 32 hidden |

Ensemble uses **majority voting** across all available models.

## Dataset

**CIC-DDoS2019** — Canadian Institute for Cybersecurity DDoS Evaluation Dataset.

- Binary classification: Benign (0) vs Attack (1)
- Multiple DDoS attack types consolidated into a single attack class
- Features include flow statistics, packet counts, flag counts, etc.
