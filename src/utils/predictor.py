"""In-memory home price predictor with startup-loaded artifacts and LRU caching."""

from functools import lru_cache
import logging
from typing import Any

import pandas as pd

from utils.imputation import HOME_FEATURE_COLUMNS, HomeFeatureImputer

logger = logging.getLogger(__name__)


class UnknownZipcodeError(KeyError):
    """Raised when a requested zipcode is absent from the demographics dataset."""


class HomePricePredictor:
    """Predicts property prices using preloaded artifacts, KNN imputation, and LRU caching."""

    def __init__(
        self,
        model: Any,
        model_features: list[str],
        demographics: dict[str, dict[str, Any]],
        imputer: HomeFeatureImputer,
        cache_size: int = 1024,
    ) -> None:
        self.model = model
        self.model_features = model_features
        self.demographics = demographics
        self.imputer = imputer
        self._cached_predict = lru_cache(maxsize=cache_size)(self._predict_uncached)

    def predict(self, payload: dict[str, Any]) -> float:
        """Return a predicted price for ``payload``, serving repeat queries from LRU cache."""
        cache_key = (
            payload.get("bedrooms"),
            payload.get("bathrooms"),
            payload.get("sqft_living"),
            payload.get("sqft_lot"),
            payload.get("floors"),
            payload.get("sqft_above"),
            payload.get("sqft_basement"),
            payload["zipcode"],
        )
        return self._cached_predict(cache_key)

    def _predict_uncached(self, cache_key: tuple[Any, ...]) -> float:
        zipcode = cache_key[-1]
        demographic_info = self.demographics.get(zipcode)
        if demographic_info is None:
            raise UnknownZipcodeError(zipcode)

        feature_dict = dict(zip(HOME_FEATURE_COLUMNS, cache_key[:-1]))
        if any(val is None for val in feature_dict.values()):
            logger.debug("Imputing missing fields for zipcode %s", zipcode)
            feature_dict = self.imputer.impute(feature_dict)

        combined_features = {**feature_dict, **demographic_info}
        input_data = pd.DataFrame([combined_features])[self.model_features]
        prediction = self.model.predict(input_data)
        return float(prediction[0])
