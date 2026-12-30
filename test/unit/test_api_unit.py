"""Unit tests for the FastAPI endpoints using an in-process TestClient."""

import pytest

from test.conftest import OPTIONAL_HOME_FIELDS


def _assert_valid_prediction(response):
    """Assert that a ``/predict`` response succeeded and returned a positive float price."""
    assert response.status_code == 200
    response_data = response.json()
    assert "predicted_price" in response_data
    assert isinstance(response_data["predicted_price"], float)
    assert response_data["predicted_price"] > 0


def test_health_endpoint(test_client):
    """Verify ``GET /health`` returns HTTP 200 with ``{"status": "healthy"}``."""
    response = test_client.get("/health")
    assert response.status_code == 200
    response_data = response.json()
    assert "status" in response_data
    assert response_data["status"] == "healthy"


def test_predict_endpoint_valid_input(test_client, sample_home_features):
    """Verify ``POST /predict`` returns a valid price when all features are provided."""
    response = test_client.post("/predict", json=sample_home_features)
    _assert_valid_prediction(response)


def test_predict_endpoint_partial_null_fields(test_client, sample_home_features):
    """Verify ``POST /predict`` accepts explicit JSON ``null`` values for optional fields."""
    payload = {**sample_home_features, "bathrooms": None, "sqft_lot": None}
    response = test_client.post("/predict", json=payload)
    _assert_valid_prediction(response)


def test_predict_endpoint_omitted_optional_fields(test_client, payload_without):
    """Verify ``POST /predict`` accepts payloads with multiple optional fields omitted."""
    payload = payload_without(["bathrooms", "sqft_lot", "floors", "sqft_above", "sqft_basement"])
    response = test_client.post("/predict", json=payload)
    _assert_valid_prediction(response)


def test_predict_endpoint_zipcode_only(test_client, payload_without):
    """Verify ``POST /predict`` imputes all home features when only ``zipcode`` is sent."""
    response = test_client.post("/predict", json=payload_without(OPTIONAL_HOME_FIELDS))
    _assert_valid_prediction(response)


@pytest.mark.parametrize("field", OPTIONAL_HOME_FIELDS)
def test_predict_endpoint_single_missing_field(test_client, payload_without, field):
    """Verify ``POST /predict`` succeeds when any single optional property is omitted."""
    response = test_client.post("/predict", json=payload_without([field]))
    _assert_valid_prediction(response)


def test_predict_endpoint_missing_zipcode_rejected(test_client, payload_without):
    """Verify ``POST /predict`` returns HTTP 422 when required ``zipcode`` is omitted."""
    response = test_client.post("/predict", json=payload_without(["zipcode"]))
    assert response.status_code == 422


def test_predict_endpoint_null_zipcode_rejected(test_client, sample_home_features):
    """Verify ``POST /predict`` returns HTTP 422 when required ``zipcode`` is ``null``."""
    payload = {**sample_home_features, "zipcode": None}
    response = test_client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize("bad_zipcode", ["", "1234", "123456", "abcde"])
def test_predict_endpoint_invalid_zipcode_format_rejected(
    test_client, sample_home_features, bad_zipcode
):
    """Verify ``POST /predict`` returns HTTP 422 for non-5-digit ``zipcode`` values."""
    payload = {**sample_home_features, "zipcode": bad_zipcode}
    response = test_client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("bedrooms", -1),
        ("bathrooms", -0.5),
        ("sqft_living", 0),
        ("sqft_lot", -100),
        ("floors", -1),
        ("sqft_above", -10),
        ("sqft_basement", -1),
    ],
)
def test_predict_endpoint_invalid_numeric_bounds_rejected(
    test_client, sample_home_features, field, bad_value
):
    """Verify ``POST /predict`` rejects out-of-range negative/zero property values."""
    payload = {**sample_home_features, field: bad_value}
    response = test_client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_endpoint_unknown_zipcode_returns_404(test_client, sample_home_features):
    """Verify ``POST /predict`` returns HTTP 404 when zipcode has no demographics."""
    payload = {**sample_home_features, "zipcode": "99999"}
    response = test_client.post("/predict", json=payload)
    assert response.status_code == 404
    assert "99999" in response.json()["detail"]


def test_process_time_header_present(test_client):
    """Verify responses include the ``X-Process-Time`` timing header."""
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.headers["X-Process-Time"].endswith("ms")


def test_predict_endpoint_unexpected_error_returns_500(
    test_client, sample_home_features, monkeypatch
):
    """Verify unexpected inference errors return HTTP 500 without leaking tracebacks."""

    def _boom(_payload):
        raise RuntimeError("corrupt model")

    monkeypatch.setattr(test_client.app.state.predictor, "predict", _boom)
    response = test_client.post("/predict", json=sample_home_features)
    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction failed"
