import numpy as np
import pandas as pd
import joblib
import json
import os
import sys

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import MODELS_DIR, ensure_dirs
from data.minerals_real_pipeline import build_real_feature_matrix, REAL_FEATURE_NAMES


def train_real_models():
    ensure_dirs()

    print("Loading real mineral dataset...")
    feat_df = build_real_feature_matrix()
    print(f"  {len(feat_df)} minerals with experimental Mohs hardness")

    X = feat_df[REAL_FEATURE_NAMES].values
    y = feat_df["Mohs_Hardness"].values

    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    models = {}

    ridge = Ridge(alpha=10.0)
    ridge.fit(X_scaled, y)
    models["Ridge"] = ridge

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features=0.7,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_scaled, y)
    models["Random Forest"] = rf

    if XGB_AVAILABLE:
        xgb = XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42,
            verbosity=0,
        )
        xgb.fit(X_scaled, y)
        models["XGBoost"] = xgb

    cv_metrics = {}
    for name, model in models.items():
        oof_preds = cross_val_predict(model, X_scaled, y, cv=cv)
        oof_preds = np.clip(oof_preds, 0.0, 10.0)
        rmse = float(np.sqrt(mean_squared_error(y, oof_preds)))
        r2 = float(r2_score(y, oof_preds))
        mae = float(mean_absolute_error(y, oof_preds))
        cv_metrics[name] = {"cv_rmse": round(rmse, 4), "cv_r2": round(r2, 4), "cv_mae": round(mae, 4)}
        print(f"  {name:20s}  CV R2={r2:.4f}  CV RMSE={rmse:.4f}  CV MAE={mae:.4f}")

    oof_ensemble = np.mean([
        cross_val_predict(m, X_scaled, y, cv=cv) for m in models.values()
    ], axis=0)
    oof_ensemble = np.clip(oof_ensemble, 0.0, 10.0)
    ens_r2 = float(r2_score(y, oof_ensemble))
    ens_rmse = float(np.sqrt(mean_squared_error(y, oof_ensemble)))
    cv_metrics["Ensemble"] = {
        "cv_rmse": round(ens_rmse, 4),
        "cv_r2": round(ens_r2, 4),
        "cv_mae": round(float(mean_absolute_error(y, oof_ensemble)), 4),
    }
    print(f"  {'Ensemble':20s}  CV R2={ens_r2:.4f}  CV RMSE={ens_rmse:.4f}")

    for name, model in models.items():
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(MODELS_DIR, f"real_{safe_name}.pkl"))

    joblib.dump(scaler, os.path.join(MODELS_DIR, "real_scaler.pkl"))
    joblib.dump(imputer, os.path.join(MODELS_DIR, "real_imputer.pkl"))
    joblib.dump(REAL_FEATURE_NAMES, os.path.join(MODELS_DIR, "real_feature_names.pkl"))

    with open(os.path.join(MODELS_DIR, "real_cv_metrics.json"), "w") as f:
        json.dump(cv_metrics, f, indent=2)

    oof_df = pd.DataFrame({
        "Name": feat_df["Name"].values,
        "Mohs_Hardness": y,
        "OOF_Ensemble": oof_ensemble,
    })
    oof_df.to_csv(os.path.join(MODELS_DIR, "real_oof_predictions.csv"), index=False)

    print(f"\nModels saved to {MODELS_DIR}")
    return models, cv_metrics, scaler, imputer


def load_real_models():
    models = {}
    for name in ["Ridge", "Random Forest", "XGBoost"]:
        safe_name = name.lower().replace(" ", "_")
        path = os.path.join(MODELS_DIR, f"real_{safe_name}.pkl")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


def load_real_scaler():
    return joblib.load(os.path.join(MODELS_DIR, "real_scaler.pkl"))


def load_real_imputer():
    return joblib.load(os.path.join(MODELS_DIR, "real_imputer.pkl"))


def load_real_cv_metrics():
    path = os.path.join(MODELS_DIR, "real_cv_metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def predict_real(feature_values: dict, models: dict, scaler, imputer) -> dict:
    X = np.array([[feature_values.get(f, np.nan) for f in REAL_FEATURE_NAMES]])
    X = imputer.transform(X)
    X_scaled = scaler.transform(X)

    individual = {}
    preds = []
    for name, model in models.items():
        p = float(np.clip(model.predict(X_scaled)[0], 0.0, 10.0))
        individual[name] = round(p, 2)
        preds.append(p)

    mean_pred = float(np.mean(preds))
    std_pred = float(np.std(preds))
    ci_low = max(0.0, mean_pred - 1.96 * std_pred)
    ci_high = min(10.0, mean_pred + 1.96 * std_pred)

    return {
        "prediction": round(mean_pred, 2),
        "uncertainty": round(std_pred, 3),
        "individual": individual,
        "confidence_interval": (round(ci_low, 2), round(ci_high, 2)),
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  Training on Real Mineral Data (5-fold CV)")
    print("=" * 60)
    models, metrics, scaler, imputer = train_real_models()
    print("\nDone.")
