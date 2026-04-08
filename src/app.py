"""
FastAPI Application for Intent Classification

REST API for multi-label support ticket intent classification.
"""

import os
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model import IntentClassifier, get_classifier

API_DESCRIPTION = """
Multi-label intent classification API for support tickets.

### Quick start
1. Open interactive docs at `/docs`
2. Call `GET /health` to verify model load
3. Use `POST /predict` for one ticket or `POST /predict/batch` for up to 100

### Tips
- `THRESHOLD` env var controls label sensitivity (default: `0.5`)
- `MODEL_DIR` env var chooses model artifact folder (default: `models`)
"""

TAGS_METADATA = [
    {"name": "Health", "description": "Service and model health checks."},
    {"name": "Info", "description": "Model metadata and available labels."},
    {"name": "Prediction", "description": "Single and batch intent prediction endpoints."},
]


# Request/Response Models
class PredictRequest(BaseModel):
    """Request model for single prediction."""

    text: str = Field(..., min_length=1, max_length=5000, description="Ticket text")

    model_config = {
        "json_schema_extra": {
            "examples": [{"text": "I can't login to my account and my payment failed"}]
        }
    }


class BatchPredictRequest(BaseModel):
    """Request model for batch prediction."""

    texts: List[str] = Field(
        ..., min_length=1, max_length=100, description="List of ticket texts"
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "texts": [
                        "I need a refund",
                        "How do I upgrade my plan?",
                        "The API is returning errors",
                    ]
                }
            ]
        }
    }


class PredictResponse(BaseModel):
    """Response model for predictions."""

    predicted_intents: List[str] = Field(..., description="List of predicted intents")
    confidence_scores: dict = Field(
        ..., description="Confidence scores for each label"
    )
    threshold: float = Field(..., description="Threshold used for predictions")


class BatchPredictResponse(BaseModel):
    """Response model for batch predictions."""

    predictions: List[PredictResponse]
    count: int


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str
    model_type: str
    labels: List[str]
    threshold: float


class ModelInfoResponse(BaseModel):
    """Response model for model information."""

    model_type: str
    threshold: float
    labels: List[str]
    num_labels: int
    model_dir: str


class HomeResponse(BaseModel):
    """Response model for API entrypoint."""

    message: str
    docs_url: str
    redoc_url: str
    health_url: str


# Global classifier instance
classifier: Optional[IntentClassifier] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    global classifier

    model_dir = os.environ.get("MODEL_DIR", "models")
    threshold = os.environ.get("THRESHOLD")
    threshold = float(threshold) if threshold else None

    print(f"Loading model from {model_dir}...")
    try:
        classifier = get_classifier(model_dir=model_dir, threshold=threshold)
        print(f"Model loaded: {classifier.model_type}")
        print(f"Labels: {classifier.labels}")
        print(f"Threshold: {classifier.threshold}")
    except Exception as e:
        print(f"Failed to load model: {e}")
        raise

    yield

    # Cleanup (if needed)
    print("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Intent Classification API",
    description=API_DESCRIPTION,
    version="1.0.0",
    lifespan=lifespan,
    openapi_tags=TAGS_METADATA,
    swagger_ui_parameters={
        "defaultModelsExpandDepth": -1,
        "docExpansion": "none",
        "displayRequestDuration": True,
        "filter": True,
        "tryItOutEnabled": True,
    },
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and model status."""
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    return HealthResponse(
        status="healthy",
        model_type=classifier.model_type,
        labels=classifier.labels,
        threshold=classifier.threshold,
    )


@app.get("/", response_model=HomeResponse, tags=["Info"])
async def home():
    """API entrypoint with useful links."""
    return HomeResponse(
        message="Intent Classification API is running. Open /docs to start.",
        docs_url="/docs",
        redoc_url="/redoc",
        health_url="/health",
    )


@app.get("/info", response_model=ModelInfoResponse, tags=["Info"])
async def model_info():
    """Get model information."""
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    return ModelInfoResponse(**classifier.get_info())


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict(request: PredictRequest):
    """
    Predict intents for a single support ticket.

    Returns predicted intent labels and confidence scores.
    """
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    try:
        result = classifier.predict(request.text)
        return PredictResponse(**result.to_dict())
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}",
        )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Prediction"])
async def predict_batch(request: BatchPredictRequest):
    """
    Predict intents for multiple support tickets (batch).

    Maximum 100 texts per request.
    """
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    if len(request.texts) > 100:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 100 texts per batch request",
        )

    try:
        results = classifier.predict_batch(request.texts)
        predictions = [PredictResponse(**r.to_dict()) for r in results]
        return BatchPredictResponse(predictions=predictions, count=len(predictions))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}",
        )


@app.get("/labels", response_model=List[str], tags=["Info"])
async def get_labels():
    """Get list of all possible intent labels."""
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    return classifier.get_labels()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
