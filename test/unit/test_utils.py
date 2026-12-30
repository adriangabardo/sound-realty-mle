"""Unit tests for imputation and data-loading utilities."""

import math

from utils.config import DEMOGRAPHICS_PATH, HOUSING_DATA_PATH
from utils.imputation import HOME_FEATURE_COLUMNS, HomeFeatureImputer
from utils.loader import get_demographics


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
