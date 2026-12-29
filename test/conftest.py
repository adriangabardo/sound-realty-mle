import os

import httpx2 as httpx
import pytest

OPTIONAL_HOME_FIELDS = (
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "sqft_above",
    "sqft_basement",
)


@pytest.fixture
def test_client():
    """Fixture for unit tests using FastAPI TestClient."""
    from fastapi.testclient import TestClient
    from src.main import app
    return TestClient(app)


@pytest.fixture(scope="session")
def api_base_url():
    """Fixture providing API base URL for integration and benchmark tests."""
    return os.getenv("API_BASE_URL", "http://localhost:8000")


@pytest.fixture(scope="session")
def http_client(api_base_url):
    """Fixture for integration and benchmark tests using httpx2."""
    with httpx.Client(base_url=api_base_url, timeout=10.0) as client:
        yield client


@pytest.fixture
def sample_home_features():
    """Fixture providing sample input data for tests."""
    return {
        "bedrooms": 3,
        "bathrooms": 2.0,
        "sqft_living": 1500.0,
        "sqft_lot": 5000.0,
        "floors": 1.0,
        "sqft_above": 1200.0,
        "sqft_basement": 300.0,
        "zipcode": "98042"
    }


@pytest.fixture
def payload_without(sample_home_features):
    """Fixture returning a helper that removes the given keys from sample_home_features."""
    def _remove(fields):
        payload = sample_home_features.copy()
        for field in fields:
            payload.pop(field, None)
        return payload

    return _remove
