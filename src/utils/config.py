"""Centralized configuration and artifact paths for the housing price API."""

import os
from pathlib import Path

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.pkl"))
MODEL_FEATURES_PATH = Path(os.getenv("MODEL_FEATURES_PATH", "model/model_features.json"))
DEMOGRAPHICS_PATH = Path(os.getenv("DEMOGRAPHICS_PATH", "data/zipcode_demographics.csv"))
HOUSING_DATA_PATH = Path(os.getenv("HOUSING_DATA_PATH", "data/kc_house_data.csv"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
