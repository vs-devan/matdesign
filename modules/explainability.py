"""
Explainability Module: SHAP-based explanations and feature importance.
Uses engineered features matching training pipeline.
"""

import numpy as np
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import FEATURE_NAMES, FEATURE_DESCRIPTIONS
from data.data_pipeline import engineer_features, ALL_FEATURE_NAMES

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


def compute_shap_values(model, X_sample, model_name="Random Forest"):
    """
    Compute SHAP values for a model.

    Args:
        model: trained model
        X_sample: scaled feature array (subset for speed)
        model_name: name of the model

    Returns:
        shap_values: SHAP Explanation object or array
        explainer: SHAP explainer
    """
    if not SHAP_AVAILABLE:
        raise ImportError("SHAP library required. Install with: pip install shap")

    if model_name == "Linear Regression":
        explainer = shap.LinearExplainer(model, X_sample)
    else:
        try:
            explainer = shap.TreeExplainer(model)
        except Exception:
            explainer = shap.KernelExplainer(model.predict, X_sample[:100])

    shap_values = explainer.shap_values(X_sample)
    return shap_values, explainer


def get_feature_importance(model, model_name="Random Forest"):
    """
    Get feature importance from the model.

    Returns:
        dict of {feature_name: importance} (for ALL features including engineered)
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        return {f: 0.0 for f in ALL_FEATURE_NAMES}

    imp_dict = {}
    for i, fname in enumerate(ALL_FEATURE_NAMES):
        if i < len(importances):
            imp_dict[fname] = float(importances[i])
        else:
            imp_dict[fname] = 0.0

    # Normalize to percentages
    total = sum(imp_dict.values())
    if total > 0:
        imp_dict = {k: v / total * 100 for k, v in imp_dict.items()}

    return dict(sorted(imp_dict.items(), key=lambda x: x[1], reverse=True))


def generate_insights(feature_importance: dict, top_n: int = 5) -> list:
    """
    Generate human-readable insight strings from feature importance.

    Returns:
        list of insight strings
    """
    insights = []
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)

    top = sorted_features[:top_n]
    insights.append(f"**Top {top_n} most influential features:**")
    for i, (fname, imp) in enumerate(top, 1):
        desc = FEATURE_DESCRIPTIONS.get(fname, fname)
        insights.append(f"{i}. **{fname}** ({imp:.1f}%): {desc}")

    if len(sorted_features) >= 2:
        top1 = sorted_features[0]
        top2 = sorted_features[1]
        ratio = top1[1] / max(top2[1], 0.001)
        if ratio > 2:
            insights.append(
                f"\n⚡ **{top1[0]}** is {ratio:.1f}× more important than the next feature, "
                f"indicating it is a dominant driver of hardness."
            )

    bottom = sorted_features[-3:]
    low_names = [f[0] for f in bottom]
    insights.append(
        f"\n📉 Least influential features: {', '.join(low_names)}"
    )

    return insights


def compute_local_shap(model, scaler, feature_values: dict, X_background, model_name="Random Forest"):
    """
    Compute SHAP values for a single prediction.
    Falls back to coefficient/importance-based approximation if SHAP not available.

    Args:
        model: trained model
        scaler: fitted StandardScaler
        feature_values: dict of raw feature values
        X_background: background data for SHAP (scaled, full features)
        model_name: name of the model

    Returns:
        dict of {feature_name: shap_value}
    """
    # Build engineered feature vector
    raw_df = pd.DataFrame([{f: feature_values.get(f, 0.0) for f in FEATURE_NAMES}])
    full_df = engineer_features(raw_df)
    X_raw = full_df[ALL_FEATURE_NAMES].values
    X_scaled = scaler.transform(X_raw)

    # Fallback: coefficient/importance-based pseudo-SHAP
    if not SHAP_AVAILABLE:
        importance = get_feature_importance(model, model_name)
        mean_scaled = np.mean(X_background[:500], axis=0)
        deviations = X_scaled[0] - mean_scaled
        result = {}
        for i, fname in enumerate(ALL_FEATURE_NAMES):
            imp = importance.get(fname, 0.0) / 100.0
            result[fname] = float(imp * deviations[i])
        return result

    try:
        if model_name == "Linear Regression":
            explainer = shap.LinearExplainer(model, X_background[:200])
        else:
            try:
                explainer = shap.TreeExplainer(model)
            except Exception:
                explainer = shap.KernelExplainer(model.predict, X_background[:100])

        shap_vals = explainer.shap_values(X_scaled)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        if len(shap_vals.shape) > 1:
            shap_vals = shap_vals[0]

        return {ALL_FEATURE_NAMES[i]: float(shap_vals[i]) for i in range(len(ALL_FEATURE_NAMES))}
    except Exception as e:
        print(f"SHAP computation failed: {e}")
        importance = get_feature_importance(model, model_name)
        mean_scaled = np.mean(X_background[:500], axis=0)
        deviations = X_scaled[0] - mean_scaled
        result = {}
        for i, fname in enumerate(ALL_FEATURE_NAMES):
            imp = importance.get(fname, 0.0) / 100.0
            result[fname] = float(imp * deviations[i])
        return result
