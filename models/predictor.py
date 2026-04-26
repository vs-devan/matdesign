"""
Predictor: loads trained models and provides inference with uncertainty estimation.
Uses engineered features matching training pipeline.
"""

import numpy as np
import pandas as pd
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import MODELS_DIR, FEATURE_NAMES
from data.data_pipeline import engineer_features, ALL_FEATURE_NAMES


def load_scaler():
    """Load the saved StandardScaler."""
    path = os.path.join(MODELS_DIR, "scaler.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    raise FileNotFoundError("Scaler not found. Run training first.")


def load_feature_bounds():
    """Load saved feature bounds (raw features only)."""
    path = os.path.join(MODELS_DIR, "feature_bounds.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return {}


def load_feature_medians():
    """Load saved feature median defaults (raw features only)."""
    path = os.path.join(MODELS_DIR, "feature_medians.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return {}


def _build_feature_vector(feature_values: dict) -> np.ndarray:
    """Build full feature vector (raw + engineered) from raw feature values."""
    # Create a DataFrame from raw features
    raw_df = pd.DataFrame([{f: feature_values.get(f, 0.0) for f in FEATURE_NAMES}])
    # Engineer additional features
    full_df = engineer_features(raw_df)
    # Return in correct order
    return full_df[ALL_FEATURE_NAMES].values


def predict(feature_values: dict, models: dict, scaler=None) -> dict:
    """
    Predict hardness from raw feature values.

    Args:
        feature_values: dict mapping feature name (raw) to value
        models: dict of {name: trained_model}
        scaler: fitted StandardScaler

    Returns:
        dict with keys:
            - prediction: ensemble mean
            - uncertainty: ensemble std
            - individual: dict of {model_name: prediction}
            - confidence_interval: (low, high) 95% CI
    """
    if scaler is None:
        scaler = load_scaler()

    # Build feature vector with engineering
    X_raw = _build_feature_vector(feature_values)
    X_scaled = scaler.transform(X_raw)

    # Predict with each model
    individual = {}
    preds = []
    for name, model in models.items():
        pred = float(model.predict(X_scaled)[0])
        # Clamp to valid Mohs range
        pred = max(0.0, min(10.0, pred))
        individual[name] = pred
        preds.append(pred)

    preds = np.array(preds)
    mean_pred = float(np.mean(preds))
    std_pred = float(np.std(preds))

    # 95% confidence interval
    ci_low = max(0.0, mean_pred - 1.96 * std_pred)
    ci_high = min(10.0, mean_pred + 1.96 * std_pred)

    return {
        "prediction": round(mean_pred, 2),
        "uncertainty": round(std_pred, 3),
        "individual": {k: round(v, 2) for k, v in individual.items()},
        "confidence_interval": (round(ci_low, 2), round(ci_high, 2)),
    }


def predict_batch(feature_dicts: list, models: dict, scaler=None) -> np.ndarray:
    """
    Predict hardness for a batch of raw feature dicts.
    Returns ensemble mean predictions.
    """
    if scaler is None:
        scaler = load_scaler()

    raw_df = pd.DataFrame(feature_dicts)
    full_df = engineer_features(raw_df)
    X_raw = full_df[ALL_FEATURE_NAMES].values
    X_scaled = scaler.transform(X_raw)

    all_preds = []
    for name, model in models.items():
        all_preds.append(model.predict(X_scaled))

    return np.mean(all_preds, axis=0)
