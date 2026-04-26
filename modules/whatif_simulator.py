"""
What-If Simulator: interactive feature manipulation with real-time prediction.
Uses engineered features matching training pipeline.
"""

import numpy as np
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import FEATURE_NAMES
from data.data_pipeline import engineer_features, ALL_FEATURE_NAMES


def _build_scaled(feature_values: dict, scaler):
    """Build engineered + scaled feature vector from raw feature values."""
    raw_df = pd.DataFrame([{f: feature_values.get(f, 0.0) for f in FEATURE_NAMES}])
    full_df = engineer_features(raw_df)
    X_raw = full_df[ALL_FEATURE_NAMES].values
    return scaler.transform(X_raw)


def simulate(feature_values: dict, models: dict, scaler) -> dict:
    """
    Predict hardness for a given set of feature values.

    Args:
        feature_values: dict mapping feature name to value
        models: dict of {name: trained_model}
        scaler: fitted StandardScaler

    Returns:
        dict with prediction, uncertainty, and individual model predictions
    """
    X_scaled = _build_scaled(feature_values, scaler)

    individual = {}
    preds = []
    for name, model in models.items():
        pred = float(model.predict(X_scaled)[0])
        pred = max(0.0, min(10.0, pred))
        individual[name] = pred
        preds.append(pred)

    preds = np.array(preds)
    return {
        "prediction": round(float(np.mean(preds)), 2),
        "uncertainty": round(float(np.std(preds)), 3),
        "individual": {k: round(v, 2) for k, v in individual.items()},
    }


def generate_trend_data(
    base_features: dict,
    vary_feature: str,
    models: dict,
    scaler,
    n_points: int = 50,
    feature_bounds: dict = None,
):
    """
    Generate trend data: vary one feature, hold others constant.

    Args:
        base_features: dict of current feature values
        vary_feature: name of feature to vary
        models: dict of trained models
        scaler: fitted StandardScaler
        n_points: number of points to sample
        feature_bounds: dict of {feature: (min, max)}

    Returns:
        dict with:
            - x: array of feature values
            - y_mean: array of predicted hardness (ensemble mean)
            - y_std: array of uncertainty
            - y_individual: dict of {model_name: array}
    """
    if feature_bounds and vary_feature in feature_bounds:
        lo, hi = feature_bounds[vary_feature]
    else:
        lo, hi = 0.0, 100.0

    x_values = np.linspace(lo, hi, n_points)
    y_individual = {name: [] for name in models}
    y_mean = []
    y_std = []

    for x_val in x_values:
        features = base_features.copy()
        features[vary_feature] = x_val

        X_scaled = _build_scaled(features, scaler)

        preds = []
        for name, model in models.items():
            pred = float(model.predict(X_scaled)[0])
            pred = max(0.0, min(10.0, pred))
            y_individual[name].append(pred)
            preds.append(pred)

        y_mean.append(float(np.mean(preds)))
        y_std.append(float(np.std(preds)))

    return {
        "x": x_values,
        "y_mean": np.array(y_mean),
        "y_std": np.array(y_std),
        "y_individual": {k: np.array(v) for k, v in y_individual.items()},
    }
