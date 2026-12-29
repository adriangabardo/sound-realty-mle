import pytest

from test.conftest import OPTIONAL_HOME_FIELDS


def _assert_valid_prediction(response):
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert isinstance(response_data["predicted_price"], float)
    assert response_data["predicted_price"] > 0


def test_health_endpoint(test_client):
    """Test the /health endpoint returns correct status."""
    response = test_client.get("/health")
    assert response.status_code == 200
    response_data = response.json()
    assert "status" in response_data
    assert response_data["status"] == "healthy"


def test_predict_endpoint_valid_input(test_client, sample_home_features):
    """Test the /predict endpoint with valid input."""
    response = test_client.post("/predict", json=sample_home_features)
    _assert_valid_prediction(response)


def test_predict_endpoint_partial_null_fields(test_client, sample_home_features):
    """Test the /predict endpoint accepts explicit null values for optional fields."""
    payload = {**sample_home_features, "bathrooms": None, "sqft_lot": None}
    response = test_client.post("/predict", json=payload)
    _assert_valid_prediction(response)


def test_predict_endpoint_omitted_optional_fields(test_client, payload_without):
    """Test the /predict endpoint accepts payloads with optional fields omitted."""
    payload = payload_without(["bathrooms", "sqft_lot", "floors", "sqft_above", "sqft_basement"])
    response = test_client.post("/predict", json=payload)
    _assert_valid_prediction(response)


def test_predict_endpoint_zipcode_only(test_client, payload_without):
    """Test the /predict endpoint accepts a payload with only zipcode provided."""
    response = test_client.post("/predict", json=payload_without(OPTIONAL_HOME_FIELDS))
    _assert_valid_prediction(response)


@pytest.mark.parametrize("field", OPTIONAL_HOME_FIELDS)
def test_predict_endpoint_single_missing_field(test_client, payload_without, field):
    """Test the /predict endpoint accepts payloads missing any single optional property."""
    response = test_client.post("/predict", json=payload_without([field]))
    _assert_valid_prediction(response)


def test_predict_endpoint_missing_zipcode_rejected(test_client, payload_without):
    """Test the /predict endpoint rejects payloads without zipcode."""
    response = test_client.post("/predict", json=payload_without(["zipcode"]))
    assert response.status_code == 422


def test_predict_endpoint_null_zipcode_rejected(test_client, sample_home_features):
    """Test the /predict endpoint rejects payloads with null zipcode."""
    payload = {**sample_home_features, "zipcode": None}
    response = test_client.post("/predict", json=payload)
    assert response.status_code == 422
