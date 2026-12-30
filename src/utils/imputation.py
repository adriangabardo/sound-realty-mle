from collections.abc import Sequence
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler

from utils.config import HOUSING_DATA_PATH

logger = logging.getLogger(__name__)

HOME_FEATURE_COLUMNS = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "sqft_above",
    "sqft_basement",
]


class HomeFeatureImputer:
    """Scaled KNN imputer pre-fitted on historical home sales data."""

    def __init__(
        self,
        data_path: str | Path = HOUSING_DATA_PATH,
        columns: Sequence[str] = HOME_FEATURE_COLUMNS,
        n_neighbors: int = 5,
    ) -> None:
        self.columns = list(columns)
        df = pd.read_csv(data_path, usecols=self.columns)
        reference_values = df[self.columns].to_numpy(dtype=float)

        self.scaler = RobustScaler()
        scaled_reference = self.scaler.fit_transform(reference_values)

        self.imputer = KNNImputer(n_neighbors=n_neighbors, weights="distance")
        self.imputer.fit(scaled_reference)
        logger.info(
            "Fitted HomeFeatureImputer on %d rows (%d features)",
            len(reference_values),
            len(self.columns),
        )

    def impute(self, feature_values: dict[str, float | int | None]) -> dict[str, float]:
        """Fill missing feature values using scaled KNN imputation.

        Preserves all non-missing input values exactly to avoid floating-point
        round-trip drift from scaling.
        """
        if all(feature_values.get(col) is not None for col in self.columns):
            return {col: float(feature_values[col]) for col in self.columns}

        row = np.array(
            [
                [
                    np.nan if feature_values.get(col) is None else float(feature_values[col])
                    for col in self.columns
                ]
            ],
            dtype=float,
        )
        scaled_row = self.scaler.transform(row)
        imputed_scaled = self.imputer.transform(scaled_row)
        imputed_row = self.scaler.inverse_transform(imputed_scaled)[0]

        return {
            col: float(feature_values[col])
            if feature_values.get(col) is not None
            else float(imputed_row[idx])
            for idx, col in enumerate(self.columns)
        }
