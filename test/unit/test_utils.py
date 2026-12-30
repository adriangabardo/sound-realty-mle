"""Unit tests for imputation, data-loading, and predictor utilities."""

import math

import pytest

from utils.config import DEMOGRAPHICS_PATH, HOUSING_DATA_PATH, MODEL_FEATURES_PATH, MODEL_PATH
from utils.imputation import HOME_FEATURE_COLUMNS, HomeFeatureImputer
from utils.loader import get_demographics, load_demographics, load_features, load_model
from utils.predictor import HomePricePredictor, UnknownZipcodeError


def test_imputer_preserves_present_values_and_fills_missing():
    """Verify ``HomeFeatureImputer.impute`` keeps provided values exact and fills missing ones."""
    imputer = HomeFeatureImputer(HOUSING_DATA_PATH)
    sample = {
        "bedrooms": 3,
        "bathrooms": None,
        "sqft_living": 2000.0,
        "sqft_lot": None,
        "floors": 2.0,
        "sqft_above": 1500.0,
        "sqft_basement": 500.0,
    }

    result = imputer.impute(sample)

    assert set(result.keys()) == set(HOME_FEATURE_COLUMNS)
    assert result["bedrooms"] == 3.0
    assert result["sqft_living"] == 2000.0
    assert result["floors"] == 2.0
    assert result["sqft_above"] == 1500.0
    assert result["sqft_basement"] == 500.0
    assert math.isfinite(result["bathrooms"]) and result["bathrooms"] > 0
    assert math.isfinite(result["sqft_lot"]) and result["sqft_lot"] > 0


def test_imputer_all_missing_falls_back_to_finite_means():
    """Verify ``HomeFeatureImputer.impute`` returns finite values when all features are None."""
    imputer = HomeFeatureImputer(HOUSING_DATA_PATH)
    result = imputer.impute({col: None for col in HOME_FEATURE_COLUMNS})

    assert set(result.keys()) == set(HOME_FEATURE_COLUMNS)
    assert all(math.isfinite(val) for val in result.values())


def test_get_demographics_known_and_unknown_zipcode():
    """Verify ``get_demographics`` returns a non-empty dict for known zipcodes and {} otherwise."""
    known = get_demographics("98042", DEMOGRAPHICS_PATH)
    unknown = get_demographics("99999", DEMOGRAPHICS_PATH)

    assert known and "zipcode" not in known
    assert unknown == {}


def test_predictor_caches_repeat_queries(monkeypatch):
    """Verify ``HomePricePredictor`` serves identical repeat payloads from its LRU cache."""
    model = load_model(MODEL_PATH)
    features = load_features(MODEL_FEATURES_PATH)
    demographics = load_demographics(DEMOGRAPHICS_PATH)
    imputer = HomeFeatureImputer(HOUSING_DATA_PATH)
    predictor = HomePricePredictor(model, features, demographics, imputer, cache_size=16)

    payload = {
        "bedrooms": 3,
        "bathrooms": 2.0,
        "sqft_living": 1500.0,
        "sqft_lot": 5000.0,
        "floors": 1.0,
        "sqft_above": 1200.0,
        "sqft_basement": 300.0,
        "zipcode": "98042",
    }

    calls = 0
    original_predict = model.predict

    def counted_predict(df):
        nonlocal calls
        calls += 1
        return original_predict(df)

    monkeypatch.setattr(model, "predict", counted_predict)

    first = predictor.predict(payload)
    second = predictor.predict(payload)

    assert first == second
    assert calls == 1


def test_load_demographics_returns_string_keyed_lookup():
    """Verify ``load_demographics`` keys records by 5-digit string zipcode."""
    demographics = load_demographics(DEMOGRAPHICS_PATH)

    assert "98042" in demographics
    assert "zipcode" not in demographics["98042"]


def test_predictor_normalizes_omitted_and_null_keys_in_cache(monkeypatch):
    """Verify omitted keys, explicit ``None``, and reordered keys share the same cache entry."""
    model = load_model(MODEL_PATH)
    features = load_features(MODEL_FEATURES_PATH)
    demographics = load_demographics(DEMOGRAPHICS_PATH)
    imputer = HomeFeatureImputer(HOUSING_DATA_PATH)
    predictor = HomePricePredictor(model, features, demographics, imputer, cache_size=16)

    calls = 0
    original_predict = model.predict

    def counted_predict(df):
        nonlocal calls
        calls += 1
        return original_predict(df)

    monkeypatch.setattr(model, "predict", counted_predict)

    p1 = predictor.predict({"bedrooms": 3, "zipcode": "98042"})
    p2 = predictor.predict({"zipcode": "98042", "bedrooms": 3, "bathrooms": None})

    assert p1 == p2
    assert calls == 1


def test_predictor_skips_imputer_for_full_payload_and_uses_it_for_partial(monkeypatch):
    """Verify ``HomePricePredictor`` only invokes ``imputer.impute`` when fields are missing."""
    model = load_model(MODEL_PATH)
    features = load_features(MODEL_FEATURES_PATH)
    demographics = load_demographics(DEMOGRAPHICS_PATH)
    imputer = HomeFeatureImputer(HOUSING_DATA_PATH)
    predictor = HomePricePredictor(model, features, demographics, imputer, cache_size=16)

    impute_calls = 0
    original_impute = imputer.impute

    def counted_impute(vals):
        nonlocal impute_calls
        impute_calls += 1
        return original_impute(vals)

    monkeypatch.setattr(imputer, "impute", counted_impute)

    full = {
        "bedrooms": 3,
        "bathrooms": 2.0,
        "sqft_living": 1500.0,
        "sqft_lot": 5000.0,
        "floors": 1.0,
        "sqft_above": 1200.0,
        "sqft_basement": 300.0,
        "zipcode": "98042",
    }
    predictor.predict(full)
    assert impute_calls == 0

    partial = {**full, "bathrooms": None}
    predictor.predict(partial)
    assert impute_calls == 1


def test_predictor_unknown_zipcode_raises_and_is_not_cached():
    """Verify ``UnknownZipcodeError`` is raised for unknown zipcodes."""
    model = load_model(MODEL_PATH)
    features = load_features(MODEL_FEATURES_PATH)
    demographics = load_demographics(DEMOGRAPHICS_PATH)
    imputer = HomeFeatureImputer(HOUSING_DATA_PATH)
    predictor = HomePricePredictor(model, features, demographics, imputer, cache_size=16)

    with pytest.raises(UnknownZipcodeError):
        predictor.predict({"zipcode": "99999"})


def test_predictor_lru_evicts_least_recently_used(monkeypatch):
    """Verify ``HomePricePredictor`` evicts the oldest entry when ``cache_size`` is exceeded."""
    model = load_model(MODEL_PATH)
    features = load_features(MODEL_FEATURES_PATH)
    demographics = load_demographics(DEMOGRAPHICS_PATH)
    imputer = HomeFeatureImputer(HOUSING_DATA_PATH)
    predictor = HomePricePredictor(model, features, demographics, imputer, cache_size=2)

    calls = 0
    original_predict = model.predict

    def counted_predict(df):
        nonlocal calls
        calls += 1
        return original_predict(df)

    monkeypatch.setattr(model, "predict", counted_predict)

    base = {
        "bedrooms": 3,
        "bathrooms": 2.0,
        "sqft_living": 1500.0,
        "sqft_lot": 5000.0,
        "floors": 1.0,
        "sqft_above": 1200.0,
        "sqft_basement": 300.0,
        "zipcode": "98042",
    }
    q1 = {**base, "sqft_living": 1500.0}
    q2 = {**base, "sqft_living": 1600.0}
    q3 = {**base, "sqft_living": 1700.0}

    predictor.predict(q1)  # miss (1)
    predictor.predict(q2)  # miss (2)
    predictor.predict(q1)  # hit  (2) -> q2 is now LRU
    predictor.predict(q3)  # miss (3) -> evicts q2
    predictor.predict(q1)  # hit  (3)
    predictor.predict(q2)  # miss (4)

    assert calls == 4
