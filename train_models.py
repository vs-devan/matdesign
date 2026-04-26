"""Enhanced training with feature engineering for better R2"""
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

print("Starting enhanced training...", flush=True)

FEATURE_NAMES = [
    "allelectrons_Total", "density_Total", "allelectrons_Average",
    "val_e_Average", "atomicweight_Average", "ionenergy_Average",
    "el_neg_chi_Average", "R_vdw_element_Average", "R_cov_element_Average",
    "zaratio_Average", "density_Average",
]
TARGET = "Hardness"
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_models")
os.makedirs(MODELS_DIR, exist_ok=True)

# Load & clean
print("Loading data...", flush=True)
df = pd.read_csv("train.csv")
if "id" in df.columns:
    df = df.drop(columns=["id"])

cols = [c for c in FEATURE_NAMES + [TARGET] if c in df.columns]
df = df[cols].copy()
df = df[~(df[FEATURE_NAMES] == 0).all(axis=1)]
df = df.dropna(subset=[TARGET])
for col in FEATURE_NAMES:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

# Outlier removal
for col in FEATURE_NAMES:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df[col] >= Q1 - 3.0 * IQR) & (df[col] <= Q3 + 3.0 * IQR)]
df = df.reset_index(drop=True)
print(f"  Clean dataset: {len(df)} rows", flush=True)

# Feature bounds & medians (raw)
feature_bounds = {}
medians = {}
for name in FEATURE_NAMES:
    feature_bounds[name] = (float(df[name].min()), float(df[name].max()))
    medians[name] = float(df[name].median())

X_raw = df[FEATURE_NAMES].values
y = df[TARGET].values

# Feature engineering: add interaction features
print("Engineering features...", flush=True)
df_eng = df[FEATURE_NAMES].copy()

# Ratio features
df_eng["electron_density_ratio"] = df_eng["allelectrons_Total"] / (df_eng["density_Total"] + 1e-8)
df_eng["ionenergy_x_elneg"] = df_eng["ionenergy_Average"] * df_eng["el_neg_chi_Average"]
df_eng["weight_x_density"] = df_eng["atomicweight_Average"] * df_eng["density_Average"]
df_eng["cov_to_vdw_ratio"] = df_eng["R_cov_element_Average"] / (df_eng["R_vdw_element_Average"] + 1e-8)
df_eng["electrons_per_vole"] = df_eng["allelectrons_Average"] / (df_eng["val_e_Average"] + 1e-8)
df_eng["density_ratio"] = df_eng["density_Total"] / (df_eng["density_Average"] + 1e-8)
df_eng["ionenergy_sq"] = df_eng["ionenergy_Average"] ** 2
df_eng["elneg_sq"] = df_eng["el_neg_chi_Average"] ** 2

ALL_FEATURES = list(df_eng.columns)
print(f"  Total features: {len(ALL_FEATURES)} (11 original + {len(ALL_FEATURES)-11} engineered)", flush=True)

X = df_eng.values

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print(f"  Train: {len(X_train)}, Test: {len(X_test)}", flush=True)

# Save scaler, bounds, medians, and feature list
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
joblib.dump(feature_bounds, os.path.join(MODELS_DIR, "feature_bounds.pkl"))
joblib.dump(medians, os.path.join(MODELS_DIR, "feature_medians.pkl"))
joblib.dump(ALL_FEATURES, os.path.join(MODELS_DIR, "all_features.pkl"))

models = {}
metrics = {}

# 1. Ridge (better than plain LR with more features)
print("\nTraining Ridge Regression...", flush=True)
lr = Ridge(alpha=1.0)
lr.fit(X_train, y_train)
models["Linear Regression"] = lr
print("  Done.", flush=True)

# 2. Random Forest — deeper, more trees
print("Training Random Forest...", flush=True)
rf = RandomForestRegressor(
    n_estimators=150, max_depth=20, min_samples_split=3,
    min_samples_leaf=1, random_state=42, n_jobs=1,
)
rf.fit(X_train, y_train)
models["Random Forest"] = rf
print("  Done.", flush=True)

# 3. Gradient Boosting — heavier
print("Training Gradient Boosting...", flush=True)
gb = GradientBoostingRegressor(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, min_samples_split=3, random_state=42,
)
gb.fit(X_train, y_train)
models["XGBoost"] = gb
print("  Done.", flush=True)

# Evaluate
print("\nEvaluating...", flush=True)
for name, model in models.items():
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    metrics[name] = {"rmse": rmse, "r2": r2, "mae": mae}

best_name = max(metrics, key=lambda k: metrics[k]["r2"])

# Save
for name, model in models.items():
    safe_name = name.lower().replace(" ", "_")
    joblib.dump(model, os.path.join(MODELS_DIR, f"{safe_name}.pkl"))
joblib.dump(metrics, os.path.join(MODELS_DIR, "metrics.pkl"))
joblib.dump(best_name, os.path.join(MODELS_DIR, "best_model_name.pkl"))

print(f"\n{'='*55}")
print(f"{'Model':<25} {'RMSE':>8} {'R2':>8} {'MAE':>8}")
print(f"{'-'*55}")
for name, m in metrics.items():
    flag = " << BEST" if name == best_name else ""
    print(f"{name:<25} {m['rmse']:>8.4f} {m['r2']:>8.4f} {m['mae']:>8.4f}{flag}")

print(f"\nBest model: {best_name} (R2 = {metrics[best_name]['r2']:.4f})")
print(f"Features used: {len(ALL_FEATURES)}")
print(f"Models saved to: {MODELS_DIR}")
print("SUCCESS!", flush=True)
