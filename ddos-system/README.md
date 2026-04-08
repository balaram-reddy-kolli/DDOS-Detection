# Real-Time DDoS Detection and Network Simulation System

An end-to-end system for **simulating DDoS attacks**, **capturing network traffic**,
**extracting flow features**, **detecting attacks with ensemble ML**, and **providing
severity analysis** through a web dashboard — built on the **CIC-DDoS2019** dataset.

## System Architecture

```
Attacker Script (Python / Locust)
        ↓
Victim Server (FastAPI)
        ↓
Packet Capture (Wireshark)
        ↓
PCAP File
        ↓
Flow Feature Extraction (CICFlowMeter / scapy)
        ↓
CSV Flow Data (77 Features)
        ↓
FastAPI Backend (ML Inference)
        ↓
Ensemble Prediction + Severity Analysis
        ↓
Streamlit Dashboard
```

## Modules

| Module | Description |
|--------|-------------|
| **Traffic Simulation** | HTTP flood attack simulator (multi-threaded Python + Locust) |
| **Packet Capture** | Wireshark-based PCAP capture during simulation |
| **Flow Feature Extraction** | PCAP → 77-feature CIC-DDoS2019 CSV (CICFlowMeter + scapy fallback) |
| **ML Detection Backend** | FastAPI with RF, XGBoost, LSTM, TFT ensemble + majority voting |
| **Severity Analysis** | Rule-based and LLM-powered attack severity classification |
| **Web Dashboard** | Streamlit frontend with predictions, analytics, simulation control |

## Project Structure

```
ddos-system/
│
├── backend/                     # ML Detection Backend
│   ├── main.py                  # FastAPI app with all endpoints
│   ├── inference.py             # Model loading & prediction (RF, XGB, LSTM, TFT)
│   ├── preprocess.py            # Feature alignment, scaling, sequencing
│   ├── severity.py              # Severity classification module
│   └── genai.py                 # GenAI/LLM severity analysis (OpenAI/Gemini)
│
├── frontend/                    # Web Dashboard
│   └── app.py                   # Streamlit multi-page application
│
├── simulation/                  # Traffic Simulation Module
│   ├── victim_server.py         # FastAPI victim server (DDoS target)
│   ├── http_flood.py            # Multi-threaded HTTP flood simulator
│   └── locustfile.py            # Locust load testing configuration
│
├── flows/                       # Flow Feature Extraction Module
│   ├── extract.py               # PCAP → CSV flow extractor
│   └── generated_flows.csv      # Output flow data (generated)
│
├── artifacts/                   # Trained Model Artifacts
│   ├── rf.pkl                   # Random Forest model
│   ├── xgb.pkl                  # XGBoost model
│   ├── lstm.pt                  # BiLSTM model weights
│   ├── tft.pt                   # TFT model weights
│   ├── tft_params.json          # TFT hyperparameters
│   ├── scaler.pkl               # StandardScaler
│   └── features.json            # Feature metadata (77 features)
│
├── export_models.py             # Training & model export script
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Quick Start

### 1. Install Dependencies

```bash
cd ddos-system
pip install -r requirements.txt
```

### 2. Train & Export Models (one-time, if no artifacts exist)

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

### 3. Start the Detection Backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

API docs available at **http://localhost:8000/docs**

### 4. Start the Dashboard

```bash
streamlit run frontend/app.py
```

Opens at **http://localhost:8501**

### 5. Run a Simulation (optional)

```bash
# Terminal 1: Start victim server
python -m simulation.victim_server --port 8888

# Terminal 2: Run attack
python -m simulation.http_flood --target http://127.0.0.1:8888 \
       --profile mixed --threads 50 --duration 60 --rate 100

# Alternative: Use Locust web UI
locust -f simulation/locustfile.py --host http://127.0.0.1:8888
# Open http://localhost:8089
```

### 6. Capture & Extract Flows

```bash
# Capture with Wireshark (loopback interface, filter: tcp.port == 8888)
# Save as traffic.pcap, then:
python -m flows.extract --pcap traffic.pcap --output flows/generated_flows.csv
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System health & loaded models |
| `GET` | `/models` | Feature metadata & model info |
| `POST` | `/predict` | Single-instance prediction |
| `POST` | `/predict_batch` | CSV batch prediction |
| `POST` | `/analyze` | Deep LLM severity analysis |
| `POST` | `/simulate` | Start traffic simulation |
| `POST` | `/extract_flows` | Extract flows from PCAP |
| `GET` | `/mitigations/{severity}` | Get mitigation recommendations |

### Single Prediction — Request

```json
{
  "features": {
    "Flow Duration": 123456,
    "Total Fwd Packets": 42,
    "...": "..."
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

## Dashboard Pages

| Page | Description |
|------|-------------|
| **Dashboard** | System overview, model info, architecture |
| **Single Prediction** | Manual/CSV feature entry with detailed analysis |
| **Batch Prediction** | CSV upload → prediction table + download |
| **Simulation & Capture** | Launch attacks, extract flows, end-to-end pipeline |
| **Analytics** | Distribution charts, model comparison, severity analysis |

## ML Models

| Model | Type | Input | Description |
|-------|------|-------|-------------|
| Random Forest | Ensemble | Tabular (77 features) | 100 trees, max_depth=20, balanced |
| XGBoost | Gradient Boosting | Tabular (77 features) | 100 trees, max_depth=8, scale_pos_weight |
| LSTM | Deep Learning (RNN) | Sequence (window=10) | Bidirectional, 2 layers, 64 hidden |
| TFT | Deep Learning (Transformer) | Sequence (window=10) | Temporal Fusion Transformer with attention |

**Ensemble Method:** Majority voting across all available models.

## Severity Levels

| Level | Risk Score | Description |
|-------|-----------|-------------|
| **Critical** | ≥ 0.80 | Extreme deviation, immediate action required |
| **High** | ≥ 0.60 | Significant attack, service degradation likely |
| **Medium** | ≥ 0.35 | Moderate intensity, monitoring recommended |
| **Low** | < 0.35 | Minor anomaly, log for analysis |

Severity is assessed via:
- **LLM API** (OpenAI GPT-4o-mini / Google Gemini) — when API key is configured  
- **Rule-based fallback** — z-score deviation analysis (no API required)

## Attack Simulation Profiles

| Profile | Method | Description |
|---------|--------|-------------|
| `get_flood` | GET | High-rate GET requests across multiple endpoints |
| `post_flood` | POST | POST flood with random payloads |
| `slowloris` | GET | Slow connection exhaustion |
| `mixed` | GET/POST | Mixed methods with burst patterns |

## GenAI Configuration

Set environment variables for LLM-powered severity analysis:

```bash
# OpenAI
set OPENAI_API_KEY=sk-...
set GENAI_PROVIDER=openai
set GENAI_MODEL=gpt-4o-mini

# Google Gemini
set GOOGLE_API_KEY=...
set GENAI_PROVIDER=gemini
set GENAI_MODEL=gemini-1.5-flash
```

Without an API key, the system automatically uses rule-based severity classification.

## Technology Stack

| Category | Technologies |
|----------|-------------|
| **Backend** | Python, FastAPI, PyTorch, scikit-learn, XGBoost |
| **Frontend** | Streamlit, Plotly |
| **Deep Learning** | PyTorch Lightning, pytorch-forecasting (TFT) |
| **Simulation** | Python threading, Locust |
| **Packet Capture** | Wireshark |
| **Flow Extraction** | CICFlowMeter, scapy (fallback) |
| **GenAI** | OpenAI API, Google Gemini (optional) |

## Dataset

**CIC-DDoS2019** — Canadian Institute for Cybersecurity DDoS Evaluation Dataset.

- **77 network flow features**
- ~56K benign + ~320K+ attack samples
- Binary classification: Benign (0) vs Attack (1)
- Multiple DDoS attack types (UDP, DNS, SYN, NTP, LDAP, etc.)

## License

MIT License
