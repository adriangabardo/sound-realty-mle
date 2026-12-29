import pytest

from test.conftest import OPTIONAL_HOME_FIELDS


def _assert_valid_prediction(response):
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert isinstance(response_data["predicted_price"], float)
    assert response_data["predicted_price"] > 0


@pytest.mark.integration
def test_predict_endpoint_integration(http_client, sample_home_features):
    """Test the /predict endpoint via HTTP using httpx client."""
    response = http_client.post("/predict", json=sample_home_features)
    _assert_valid_prediction(response)


@pytest.mark.integration
@pytest.mark.parametrize("field", OPTIONAL_HOME_FIELDS)
def test_predict_missing_property_integration(http_client, payload_without, field):
    """Test the /predict endpoint accepts payloads missing each optional property."""
    response = http_client.post("/predict", json=payload_without([field]))
    _assert_valid_prediction(response)


@pytest.mark.integration
def test_predict_partial_payload_integration(http_client, payload_without):
    """Test the /predict endpoint accepts partial payloads with omitted fields."""
    response = http_client.post("/predict", json=payload_without(["bathrooms", "sqft_lot"]))
    _assert_valid_prediction(response)


@pytest.mark.integration
def test_predict_zipcode_only_integration(http_client, payload_without):
    """Test the /predict endpoint accepts payloads with only zipcode provided."""
    response = http_client.post("/predict", json=payload_without(OPTIONAL_HOME_FIELDS))
    _assert_valid_prediction(response)


@pytest.mark.integration
def test_predict_missing_zipcode_integration(http_client, payload_without):
    """Test the /predict endpoint rejects payloads missing zipcode."""
    response = http_client.post("/predict", json=payload_without(["zipcode"]))
    assert response.status_code == 422


@pytest.mark.integration
def test_health_endpoint_integration(http_client):
    """Test the /health endpoint via HTTP using httpx client."""
    response = http_client.get("/health")
    assert response.status_code == 200
    response_data = response.json()
    assert "status" in response_data
    assert response_data["status"] == "healthy"
