"""
FastAPI backend for the DDoS Detection & Severity Prediction System.

Endpoints:
    GET  /health          – liveness check
    GET  /models          – list available models + feature metadata
    POST /predict         – single-instance prediction
    POST /predict_batch   – CSV-based batch prediction
"""

import io
import logging
import os
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.genai import SeverityPredictor, SeverityResult, AnalysisResult
from backend.inference import ModelRegistry
from backend.preprocess import Preprocessor

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("ddos-api")

# ---------------------------------------------------------------------------
# Globals (populated at startup)
# ---------------------------------------------------------------------------
ARTIFACTS_DIR = os.environ.get("ARTIFACTS_DIR", "artifacts")

registry: Optional[ModelRegistry] = None
preprocessor: Optional[Preprocessor] = None
severity_predictor: Optional[SeverityPredictor] = None


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global registry, preprocessor, severity_predictor
    logger.info("Loading model artifacts from %s ...", ARTIFACTS_DIR)
    try:
        preprocessor = Preprocessor(ARTIFACTS_DIR)
        registry = ModelRegistry(ARTIFACTS_DIR)
        severity_predictor = SeverityPredictor(
            provider=os.environ.get("GENAI_PROVIDER", "openai"),
            api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
            model_name=os.environ.get("GENAI_MODEL"),
        )
        logger.info("Startup complete — models: %s", registry.available_models)
    except Exception:
        logger.error("Failed to load artifacts:\n%s", traceback.format_exc())
    yield
    logger.info("Shutting down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="DDoS Detection & Severity Prediction API",
    version="1.0.0",
    description="Multi-model DDoS detection with GenAI severity assessment",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class FeaturesInput(BaseModel):
    """Single-instance feature input."""
    features: Dict[str, float] = Field(
        ..., description="Map of feature_name → float value"
    )


class PredictionResult(BaseModel):
    rf_prediction: Optional[int] = None
    rf_confidence: Optional[float] = None
    xgb_prediction: Optional[int] = None
    xgb_confidence: Optional[float] = None
    lstm_prediction: Optional[int] = None
    lstm_confidence: Optional[float] = None
    tft_prediction: Optional[int] = None
    tft_confidence: Optional[float] = None
    final_prediction: int = 0
    confidence: float = 0.5
    label: str = "Benign"
    severity: Optional[str] = None
    severity_details: Optional[Dict[str, Any]] = None


class BatchPredictionRow(BaseModel):
    index: int
    final_prediction: int
    label: str
    confidence: float
    severity: Optional[str] = None
    rf_prediction: Optional[int] = None
    xgb_prediction: Optional[int] = None
    lstm_prediction: Optional[int] = None


class BatchResponse(BaseModel):
    total: int
    attack_count: int
    benign_count: int
    predictions: List[BatchPredictionRow]


class HealthResponse(BaseModel):
    status: str
    models_loaded: List[str]
    n_features: int
    genai_available: bool


class ModelsResponse(BaseModel):
    available_models: List[str]
    feature_names: List[str]
    n_features: int
    window_size: int


class AnalyzeInput(BaseModel):
    """Input for deep LLM analysis of a detected attack."""
    features: Dict[str, float] = Field(
        ..., description="Map of feature_name → float value"
    )
    prediction_result: Dict[str, Any] = Field(
        ..., description="The prediction result from /predict"
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health():
    if registry is None:
        raise HTTPException(503, "Models not loaded")
    return HealthResponse(
        status="ok",
        models_loaded=registry.available_models,
        n_features=registry.n_features,
        genai_available=severity_predictor.has_api_key if severity_predictor else False,
    )


@app.get("/models", response_model=ModelsResponse)
async def models_info():
    if registry is None:
        raise HTTPException(503, "Models not loaded")
    return ModelsResponse(
        available_models=registry.available_models,
        feature_names=registry.feature_names,
        n_features=registry.n_features,
        window_size=registry.window_size,
    )


@app.post("/predict", response_model=PredictionResult)
async def predict_single(body: FeaturesInput):
    """Run all models on a single feature vector and return predictions + severity."""
    if registry is None or preprocessor is None:
        raise HTTPException(503, "Models not loaded")

    try:
        # Preprocess
        X_scaled = preprocessor.preprocess_single(body.features)  # (1, n_features)
        X_seq = preprocessor.make_sequences(X_scaled)  # (n_seq, ws, nf)

        # Inference
        raw = registry.predict_all(X_scaled, X_seq)

        # Build result (take index 0 since single sample)
        def _first(lst):
            return lst[0] if lst else None

        pred = _first(raw.get("final_prediction", [0]))
        conf = _first(raw.get("confidence", [0.5]))
        label = "Attack" if pred == 1 else "Benign"

        result = PredictionResult(
            rf_prediction=_first(raw.get("rf_prediction")),
            rf_confidence=_first(raw.get("rf_confidence")),
            xgb_prediction=_first(raw.get("xgb_prediction")),
            xgb_confidence=_first(raw.get("xgb_confidence")),
            lstm_prediction=_first(raw.get("lstm_prediction")),
            lstm_confidence=_first(raw.get("lstm_confidence")),
            tft_prediction=_first(raw.get("tft_prediction")),
            tft_confidence=_first(raw.get("tft_confidence")),
            final_prediction=pred,
            confidence=conf,
            label=label,
        )

        # Severity (only for attacks)
        if pred == 1 and severity_predictor is not None:
            try:
                sev = severity_predictor.predict(
                    X_scaled[0], preprocessor.feature_names, conf, "Ensemble"
                )
                result.severity = sev.severity
                result.severity_details = sev.to_dict()
            except Exception as sev_err:
                logger.warning("Severity prediction failed: %s", sev_err)
                result.severity = "Unknown"
                result.severity_details = {
                    "severity": "Unknown",
                    "attack_type": "Unknown",
                    "explanation": "Severity assessment failed.",
                    "mitigation": "Monitor traffic manually.",
                    "risk_score": conf,
                    "source": "error_fallback",
                    "raw_response": "",
                }

        return result

    except Exception as e:
        logger.error("Prediction error: %s", traceback.format_exc())
        raise HTTPException(500, detail=str(e))


@app.post("/predict_batch", response_model=BatchResponse)
async def predict_batch(file: UploadFile = File(...)):
    """Accept a CSV upload and return per-row predictions."""
    if registry is None or preprocessor is None:
        raise HTTPException(503, "Models not loaded")

    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content), low_memory=False)
        logger.info("Batch upload: %d rows, %d cols", len(df), df.shape[1])

        X_scaled = preprocessor.preprocess_dataframe(df)
        X_seq = preprocessor.make_sequences(X_scaled)

        raw = registry.predict_all(X_scaled, X_seq)

        rows: List[BatchPredictionRow] = []
        final_preds = raw.get("final_prediction", [0] * len(df))
        confs = raw.get("confidence", [0.5] * len(df))

        for i in range(len(df)):
            p = final_preds[i]
            rows.append(BatchPredictionRow(
                index=i,
                final_prediction=p,
                label="Attack" if p == 1 else "Benign",
                confidence=confs[i],
                rf_prediction=raw.get("rf_prediction", [None] * len(df))[i],
                xgb_prediction=raw.get("xgb_prediction", [None] * len(df))[i],
                lstm_prediction=raw.get("lstm_prediction", [None] * len(df))[i],
            ))

        # Optional: severity for attacks
        attack_indices = [i for i, p in enumerate(final_preds) if p == 1]
        if attack_indices and severity_predictor is not None:
            sample_idx = attack_indices[:200]  # cap
            attack_features = X_scaled[sample_idx]
            attack_confs = np.array(confs)[sample_idx]
            sev_results = severity_predictor.predict_batch(
                attack_features, preprocessor.feature_names,
                attack_confs, "Ensemble",
            )
            for j, idx in enumerate(sample_idx):
                rows[idx].severity = sev_results[j].severity

        attack_count = sum(1 for r in rows if r.final_prediction == 1)
        return BatchResponse(
            total=len(rows),
            attack_count=attack_count,
            benign_count=len(rows) - attack_count,
            predictions=rows,
        )

    except Exception as e:
        logger.error("Batch error: %s", traceback.format_exc())
        raise HTTPException(500, detail=str(e))


@app.post("/analyze")
async def analyze_attack(body: AnalyzeInput):
    """Deep LLM-powered analysis of a detected attack."""
    if registry is None or preprocessor is None:
        raise HTTPException(503, "Models not loaded")
    if severity_predictor is None:
        raise HTTPException(503, "Severity predictor not loaded")

    try:
        pred_result = body.prediction_result
        if pred_result.get("final_prediction") != 1:
            raise HTTPException(400, "Analysis is only available for detected attacks")

        # Preprocess features
        X_scaled = preprocessor.preprocess_single(body.features)  # (1, n_features)

        confidence = pred_result.get("confidence", 0.5)
        severity = pred_result.get("severity", "Unknown")
        sev_details = pred_result.get("severity_details", {})
        attack_type = sev_details.get("attack_type", "Unknown")

        analysis = severity_predictor.deep_analyze(
            feature_values=X_scaled[0],
            feature_names=preprocessor.feature_names,
            confidence=confidence,
            severity=severity,
            attack_type=attack_type,
            model_results=pred_result,
        )

        return analysis.to_dict()

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Analysis error: %s", traceback.format_exc())
        raise HTTPException(500, detail=str(e))
