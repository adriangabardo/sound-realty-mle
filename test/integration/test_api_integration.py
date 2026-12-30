"""End-to-end integration tests against the live Dockerized API service."""

import pytest

from test.conftest import OPTIONAL_HOME_FIELDS


def _assert_valid_prediction(response):
    """Assert that a ``/predict`` response succeeded and returned a positive float price."""
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert isinstance(response_data["predicted_price"], float)
    assert response_data["predicted_price"] > 0


@pytest.mark.integration
def test_predict_endpoint_integration(http_client, sample_home_features):
    """Verify ``POST /predict`` over HTTP succeeds with a complete feature payload."""
    response = http_client.post("/predict", json=sample_home_features)
    _assert_valid_prediction(response)


@pytest.mark.integration
@pytest.mark.parametrize("field", OPTIONAL_HOME_FIELDS)
def test_predict_missing_property_integration(http_client, payload_without, field):
    """Verify ``POST /predict`` over HTTP succeeds when each optional property is omitted."""
    response = http_client.post("/predict", json=payload_without([field]))
    _assert_valid_prediction(response)


@pytest.mark.integration
def test_predict_partial_payload_integration(http_client, partial_payload):
    """Verify ``POST /predict`` over HTTP succeeds for all 127 missing-property combinations."""
    response = http_client.post("/predict", json=partial_payload)
    _assert_valid_prediction(response)


@pytest.mark.integration
def test_predict_zipcode_only_integration(http_client, payload_without):
    """Verify ``POST /predict`` over HTTP imputes all optional properties given only ``zipcode``."""
    response = http_client.post("/predict", json=payload_without(OPTIONAL_HOME_FIELDS))
    _assert_valid_prediction(response)


@pytest.mark.integration
def test_predict_missing_zipcode_integration(http_client, payload_without):
    """Verify ``POST /predict`` over HTTP returns HTTP 422 when ``zipcode`` is missing."""
    response = http_client.post("/predict", json=payload_without(["zipcode"]))
    assert response.status_code == 422


@pytest.mark.integration
def test_health_endpoint_integration(http_client):
    """Verify ``GET /health`` over HTTP returns HTTP 200 with ``{"status": "healthy"}``."""
    response = http_client.get("/health")
    assert response.status_code == 200
    response_data = response.json()
    assert "status" in response_data
    assert response_data["status"] == "healthy"
