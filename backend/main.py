"""
main.py
-------
FastAPI backend for the AI-Powered Wireless Signal Quality Predictor.

Endpoints:
- GET  /health   : Service health check and model metadata.
- POST /predict  : Predicts 0-100 signal quality score, human-readable label,
                   and color indicator from tower distance, interference, and band.
- GET  /docs     : Auto-generated Swagger UI documentation.
"""

from contextlib import asynccontextmanager
import json
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model_training import METRICS_PATH, MODEL_PATH, train_and_save_model

# Global container for the loaded scikit-learn pipeline and metrics
ml_state: dict = {"model": None, "metrics": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load trained ML model on startup (or train it if not yet generated)."""
    if not MODEL_PATH.exists():
        ml_state["metrics"] = train_and_save_model()
    elif METRICS_PATH.exists():
        ml_state["metrics"] = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    ml_state["model"] = joblib.load(MODEL_PATH)
    yield
    ml_state.clear()


app = FastAPI(
    title="Wireless Signal Quality Predictor API",
    description=(
        "AI-powered 5G/6G wireless signal quality predictor trained on "
        "NVIDIA Sionna-inspired channel simulation data."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for local React development servers
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    """Validated input parameters for wireless signal prediction."""

    distance_from_tower: float = Field(
        ...,
        ge=10.0,
        le=5000.0,
        description="Distance from the base station tower in meters (10 - 5000).",
        json_schema_extra={"example": 450.0},
    )
    interference_level: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized ambient RF interference level on a 0.0 to 1.0 scale.",
        json_schema_extra={"example": 0.25},
    )
    frequency_band: Literal["sub-6GHz", "mmWave"] = Field(
        ...,
        description="Carrier frequency band ('sub-6GHz' or 'mmWave').",
        json_schema_extra={"example": "sub-6GHz"},
    )


class PredictionResponse(BaseModel):
    """Predicted signal quality score and human-readable interpretation."""

    signal_quality: float = Field(..., description="Predicted quality score (0 - 100).")
    quality_label: Literal["Excellent", "Good", "Fair", "Poor"]
    color_indicator: Literal["green", "yellow", "red"]
    estimated_snr_db: float = Field(..., description="Approximate SNR in decibels (dB).")


class HealthResponse(BaseModel):
    """API health status and loaded model info."""

    status: str
    model_loaded: bool
    metrics: dict | None = None


def classify_signal(score: float) -> tuple[str, str]:
    """Map numeric 0-100 score to a quality label and UI color indicator."""
    if score >= 75.0:
        return "Excellent", "green"
    if score >= 55.0:
        return "Good", "yellow"
    if score >= 35.0:
        return "Fair", "yellow"
    return "Poor", "red"


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return API status and confirm whether the ML model is loaded."""
    return HealthResponse(
        status="ok",
        model_loaded=ml_state["model"] is not None,
        metrics=ml_state["metrics"],
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_signal_quality(payload: PredictionRequest) -> PredictionResponse:
    """Predict wireless signal quality for the given channel parameters."""
    model = ml_state.get("model")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="ML model is not loaded. Run model_training.py first.",
        )

    input_df = pd.DataFrame(
        [
            {
                "distance_from_tower": payload.distance_from_tower,
                "interference_level": payload.interference_level,
                "frequency_band": payload.frequency_band,
            }
        ]
    )

    raw_pred = float(model.predict(input_df)[0])
    clamped_score = round(max(0.0, min(100.0, raw_pred)), 2)

    label, color = classify_signal(clamped_score)
    estimated_snr_db = round((clamped_score / 100.0) * 45.0 - 10.0, 2)

    return PredictionResponse(
        signal_quality=clamped_score,
        quality_label=label,
        color_indicator=color,
        estimated_snr_db=estimated_snr_db,
    )
