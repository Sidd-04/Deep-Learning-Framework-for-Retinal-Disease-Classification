"""FastAPI backend for RetinaAI – Retinal Disease Detection."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from backend.explainability import generate_gradcam_explanation
from backend.model_loader import ModelBundle, load_model_bundle
from backend.prediction import run_prediction
from backend.preprocessing import ImageValidationError, prepare_inputs

_bundle: Optional[ModelBundle] = None


# Loads the model once when FastAPI starts
@asynccontextmanager
async def lifespan(_: FastAPI):
    global _bundle
    _bundle = load_model_bundle()
    yield


app = FastAPI(title="RetinaAI API", version="1.0.0", lifespan=lifespan)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    classes: List[str]
    error: Optional[str] = None


class PredictionResponse(BaseModel):
    predicted_class: str
    predicted_index: int
    confidence: float
    confidence_percent: float
    probabilities: Dict[str, float]
    class_names: List[str]


class ExplainResponse(BaseModel):
    predicted_class: str
    predicted_index: int
    target_class: str
    confidence: float
    confidence_percent: float
    probabilities: Dict[str, float]
    class_names: List[str]
    heatmap_base64: str
    overlay_base64: str
    target_layer: str


# Ensures the model bundle is loaded before handling inference requests
def _require_bundle() -> ModelBundle:
    if _bundle is None or not _bundle.loaded:
        detail = _bundle.error if _bundle else "Model not initialized."
        raise HTTPException(status_code=503, detail=f"Model unavailable: {detail}")
    return _bundle


# Returns basic API welcome metadata
@app.get("/")
def root() -> Dict[str, str]:
    return {"message": "Welcome to RetinaAI – Retinal Disease Detection API.", "health": "/health"}


# Reports backend and model readiness
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if _bundle is None:
        return HealthResponse(status="error", model_loaded=False, device="unknown", classes=[], error="Not initialized.")
    return HealthResponse(
        status="ok" if _bundle.loaded else "error",
        model_loaded=_bundle.loaded,
        device=str(_bundle.device),
        classes=_bundle.display_names,
        error=_bundle.error,
    )


# Classifies an uploaded retinal fundus image
@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    bundle = _require_bundle()
    try:
        _, tensor = prepare_inputs(await file.read(), file.filename)
        return PredictionResponse(**run_prediction(bundle, tensor))
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


# Generates prediction probabilities and Grad-CAM++ heatmap/overlay images
@app.post("/explain", response_model=ExplainResponse)
async def explain(
    file: UploadFile = File(...),
    target_class: Optional[int] = Query(default=None, ge=0, le=3),
) -> ExplainResponse:
    bundle = _require_bundle()
    try:
        enhanced_bgr, tensor = prepare_inputs(await file.read(), file.filename)
        return ExplainResponse(**generate_gradcam_explanation(bundle, enhanced_bgr, tensor, target_class))
    except (ImageValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Grad-CAM generation failed: {exc}") from exc
