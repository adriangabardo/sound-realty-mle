"""FastAPI application entry point for the Sound Realty home price API."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from api.endpoints import router as api_router
from utils.config import DEMOGRAPHICS_PATH, LOG_LEVEL, MODEL_FEATURES_PATH, MODEL_PATH
from utils.imputation import HomeFeatureImputer
from utils.loader import load_demographics, load_features, load_model
from utils.predictor import HomePricePredictor

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize startup resources and clean up on shutdown."""
    logger.info("Loading model, features, demographics, and imputer at startup")
    imputer = HomeFeatureImputer()
    model = load_model(MODEL_PATH)
    model_features = load_features(MODEL_FEATURES_PATH)
    demographics = load_demographics(DEMOGRAPHICS_PATH)

    app.state.imputer = imputer
    app.state.predictor = HomePricePredictor(
        model=model,
        model_features=model_features,
        demographics=demographics,
        imputer=imputer,
    )
    yield
    logger.info("Shutting down API")


app = FastAPI(
    title="Sound Realty Home Price API",
    description=(
        "REST API for estimating Seattle-area property values with KNN missing-data imputation."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Log request status/duration and expose X-Process-Time header."""
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time"] = f"{duration_ms:.2f}ms"
    logger.info(
        "%s %s -> %d (%.2fms)",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


app.include_router(api_router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
