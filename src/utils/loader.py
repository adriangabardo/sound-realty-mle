"""Utility functions for loading model artifacts and zipcode demographics."""

import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd


def load_model(model_path: str | Path) -> Any:
    """Load a serialized scikit-learn model from disk."""
    with Path(model_path).open("rb") as model_file:
        return pickle.load(model_file)


def load_features(features_path: str | Path) -> list[str]:
    """Load the ordered list of model feature names from JSON."""
    with Path(features_path).open("r") as features_file:
        return json.load(features_file)


def load_demographics(demographics_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load all zipcode demographic records into an O(1) lookup dictionary."""
    demographics = pd.read_csv(demographics_path, dtype={"zipcode": str})
    return demographics.set_index("zipcode").to_dict(orient="index")


def get_demographics(zipcode: str, demographics_path: str | Path) -> dict[str, Any]:
    """Look up demographic features for a given 5-digit zipcode.

    Returns an empty dict if the zipcode is not present in the CSV.
    """
    demographics = pd.read_csv(demographics_path, dtype={"zipcode": str})
    match = demographics[demographics["zipcode"] == zipcode].drop(columns="zipcode")
    return match.to_dict(orient="records")[0] if not match.empty else {}
