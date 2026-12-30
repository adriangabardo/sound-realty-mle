"""API route handlers and request/response schemas."""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
import pandas as pd
from pydantic import BaseModel, Field

from utils.config import DEMOGRAPHICS_PATH, MODEL_FEATURES_PATH, MODEL_PATH
from utils.imputation import HOME_FEATURE_COLUMNS
from utils.loader import get_demographics, load_features, load_model

logger = logging.getLogger(__name__)
router = APIRouter()


class HomeFeatures(BaseModel):
    """Input payload for property valuation. Only ``zipcode`` is required."""

    bedrooms: Optional[int] = Field(default=None, ge=0, description="Number of bedrooms")
    bathrooms: Optional[float] = Field(default=None, ge=0, description="Number of bathrooms")
    sqft_living: Optional[float] = Field(default=None, gt=0, description="Interior living area (sq ft)")
    sqft_lot: Optional[float] = Field(default=None, gt=0, description="Lot area (sq ft)")
    floors: Optional[float] = Field(default=None, ge=0, description="Number of floors")
    sqft_above: Optional[float] = Field(default=None, ge=0, description="Above-ground living area (sq ft)")
    sqft_basement: Optional[float] = Field(default=None, ge=0, description="Basement area (sq ft)")
    zipcode: str = Field(..., pattern=r"^\d{5}$", description="5-digit US zipcode")


class HealthResponse(BaseModel):
    """Response payload for container health checks."""

    status: str


class PredictionResponse(BaseModel):
    """Response payload containing the estimated property value."""

    predicted_price: float


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint for container orchestration."""
    return HealthResponse(status="healthy")


@router.post("/predict", response_model=PredictionResponse)
async def predict(home_features: HomeFeatures, request: Request) -> PredictionResponse:
    """Estimate property price from home features and zipcode demographics."""
    payload = home_features.model_dump()

    demographic_info = get_demographics(home_features.zipcode, DEMOGRAPHICS_PATH)
    if not demographic_info:
        logger.warning("Prediction requested for unknown zipcode: %s", home_features.zipcode)
        raise HTTPException(
            status_code=404,
            detail=f"Demographics not found for zipcode '{home_features.zipcode}'",
        )

    missing_fields = [col for col in HOME_FEATURE_COLUMNS if payload.get(col) is None]
    if missing_fields:
        logger.debug("Imputing missing fields %s for zipcode %s", missing_fields, home_features.zipcode)
        payload.update(request.app.state.imputer.impute(payload))

    try:
        model = load_model(MODEL_PATH)
        model_features = load_features(MODEL_FEATURES_PATH)

        combined_features = {**payload, **demographic_info}
        input_data = pd.DataFrame([combined_features])[model_features]
        prediction = model.predict(input_data)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed for zipcode %s", home_features.zipcode)
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    return PredictionResponse(predicted_price=float(prediction[0]))
