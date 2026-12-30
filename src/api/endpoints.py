"""API route handlers and request/response schemas."""

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from utils.predictor import UnknownZipcodeError

logger = logging.getLogger(__name__)
router = APIRouter()


class HomeFeatures(BaseModel):
    """Input payload for property valuation. Only ``zipcode`` is required."""

    bedrooms: int | None = Field(default=None, ge=0, description="Number of bedrooms")
    bathrooms: float | None = Field(default=None, ge=0, description="Number of bathrooms")
    sqft_living: float | None = Field(
        default=None, gt=0, description="Interior living area (sq ft)"
    )
    sqft_lot: float | None = Field(default=None, gt=0, description="Lot area (sq ft)")
    floors: float | None = Field(default=None, ge=0, description="Number of floors")
    sqft_above: float | None = Field(
        default=None, ge=0, description="Above-ground living area (sq ft)"
    )
    sqft_basement: float | None = Field(default=None, ge=0, description="Basement area (sq ft)")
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
def predict(home_features: HomeFeatures, request: Request) -> PredictionResponse:
    """Estimate property price from home features and zipcode demographics."""
    try:
        price = request.app.state.predictor.predict(home_features.model_dump())
    except UnknownZipcodeError as exc:
        logger.warning("Prediction requested for unknown zipcode: %s", home_features.zipcode)
        raise HTTPException(
            status_code=404,
            detail=f"Demographics not found for zipcode '{home_features.zipcode}'",
        ) from exc
    except Exception as exc:
        logger.exception("Prediction failed for zipcode %s", home_features.zipcode)
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    return PredictionResponse(predicted_price=price)
