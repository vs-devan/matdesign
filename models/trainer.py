"""
Model trainer: trains Linear Regression, Random Forest, and XGBoost,
evaluates them, selects the best, and saves all models.
"""

import numpy as np
import joblib
import os
import sys

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import MODELS_DIR, MODEL_NAMES, ensure_dirs


def train_models(X_train, y_train, X_test, y_test):
    """
    Train LR, RF, and XGBoost models on the provided data.

    Returns:
        models: dict of {name: trained_model}
        metrics: dict of {name: {rmse, r2, mae}}
        best_name: name of the best model by R²
    """
    # Import xgboost here to handle if not installed
    try:
        from xgboost import XGBRegressor
        xgb_available = True
    except ImportError:
        xgb_available = False
        print("WARNING: XGBoost not available, skipping.")

    ensure_dirs()

    models = {}
    metrics = {}

    # 1. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    models["Linear Regression"] = lr

    # 2. Random Forest
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    # 3. XGBoost (or GradientBoosting fallback)
    if xgb_available:
        xgb = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
        xgb.fit(X_train, y_train)
        models["XGBoost"] = xgb
    else:
        # Fallback to sklearn GradientBoostingRegressor
        gb = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        )
        gb.fit(X_train, y_train)
        models["XGBoost"] = gb  # Use same key for compatibility

    # Evaluate all models
    for name, model in models.items():
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        metrics[name] = {"rmse": rmse, "r2": r2, "mae": mae}

    # Select best by R²
    best_name = max(metrics, key=lambda k: metrics[k]["r2"])

    # Save models and metrics
    for name, model in models.items():
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(MODELS_DIR, f"{safe_name}.pkl"))

    joblib.dump(metrics, os.path.join(MODELS_DIR, "metrics.pkl"))
    joblib.dump(best_name, os.path.join(MODELS_DIR, "best_model_name.pkl"))

    return models, metrics, best_name


def load_trained_models():
    """Load all saved models from disk."""
    models = {}
    for name in MODEL_NAMES:
        safe_name = name.lower().replace(" ", "_")
        path = os.path.join(MODELS_DIR, f"{safe_name}.pkl")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


def load_metrics():
    """Load saved model metrics."""
    path = os.path.join(MODELS_DIR, "metrics.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return {}


def load_best_model_name():
    """Load name of the best model."""
    path = os.path.join(MODELS_DIR, "best_model_name.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return "Random Forest"


if __name__ == "__main__":
    from data.data_pipeline import prepare_data

    print("=" * 60)
    print("  Training Models")
    print("=" * 60)

    X_train, X_test, y_train, y_test, scaler, bounds, df = prepare_data()
    models, metrics, best = train_models(X_train, y_train, X_test, y_test)

    print(f"\n{'Model':<25} {'RMSE':>8} {'R²':>8} {'MAE':>8}")
    print("-" * 55)
    for name, m in metrics.items():
        flag = " ★" if name == best else ""
        print(f"{name:<25} {m['rmse']:>8.4f} {m['r2']:>8.4f} {m['mae']:>8.4f}{flag}")

    print(f"\n✅ Best model: {best} (R² = {metrics[best]['r2']:.4f})")
    print(f"   Models saved to {MODELS_DIR}")
