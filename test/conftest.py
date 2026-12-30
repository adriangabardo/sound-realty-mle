"""Shared pytest fixtures and payload builders for unit, integration, and benchmark suites."""

import itertools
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
"""Tuple of all optional numeric home feature names accepted by ``/predict`` (excludes required ``zipcode``)."""

MISSING_FIELD_COMBINATIONS = [
    combo
    for r in range(1, len(OPTIONAL_HOME_FIELDS) + 1)
    for combo in itertools.combinations(OPTIONAL_HOME_FIELDS, r)
]
"""All 127 non-empty combinations (sizes 1..7) of ``OPTIONAL_HOME_FIELDS`` used to parametrize ``partial_payload``."""


@pytest.fixture
def test_client():
    """Yield an in-process FastAPI ``TestClient`` for unit tests.

    Uses a context manager so FastAPI's ``lifespan`` startup and shutdown hooks
    (including pre-fitting the KNN imputer) execute during tests.

    Yields:
        TestClient: Configured FastAPI test client bound to ``src.main.app``.
    """
    from fastapi.testclient import TestClient
    from src.main import app
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def api_base_url():
    """Return the base URL of the running API container for HTTP test suites.

    Reads ``API_BASE_URL`` from the environment, defaulting to
    ``http://localhost:8000`` for local runs.

    Returns:
        str: Base URL used by integration and benchmark HTTP clients.
    """
    return os.getenv("API_BASE_URL", "http://localhost:8000")


@pytest.fixture(scope="session")
def http_client(api_base_url):
    """Yield a session-scoped ``httpx2.Client`` for integration and benchmark tests.

    Reuses a persistent connection pool across requests so benchmark timings
    are not skewed by repeated socket creation.

    Args:
        api_base_url: Base URL fixture pointing at the target API service.

    Yields:
        httpx2.Client: Configured HTTP client with a 10-second timeout.
    """
    with httpx.Client(base_url=api_base_url, timeout=10.0) as client:
        yield client


@pytest.fixture
def sample_home_features():
    """Return a complete, valid ``/predict`` request payload.

    Used directly by full-payload tests and as the baseline dict for
    constructing partial or invalid payloads via ``payload_without``.

    Returns:
        dict[str, int | float | str]: Sample home features with all fields populated.
    """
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
    """Return a factory that builds a copy of ``sample_home_features`` omitting keys.

    Args:
        sample_home_features: Complete baseline payload fixture.

    Returns:
        Callable[[Iterable[str]], dict]: Function accepting field names to drop
            from a fresh copy of the baseline payload.
    """
    def _remove(fields):
        payload = sample_home_features.copy()
        for field in fields:
            payload.pop(field, None)
        return payload

    return _remove


@pytest.fixture(
    params=MISSING_FIELD_COMBINATIONS,
    ids=lambda fields: ",".join(fields),
)
def partial_payload(request, payload_without):
    """Yield a partial ``/predict`` payload for each non-empty subset of optional fields.

    Parametrized across all 127 combinations (sizes 1 through 7) of
    ``OPTIONAL_HOME_FIELDS`` so every possible combination of missing home
    properties is exercised while keeping ``zipcode`` present.

    Args:
        request: Pytest fixture request containing the tuple of fields to omit.
        payload_without: Factory fixture that strips the requested keys.

    Returns:
        dict: Partial payload missing the parametrized combination of fields.
    """
    return payload_without(request.param)
