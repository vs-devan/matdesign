import pandas as pd
import numpy as np
import os
import joblib
import json
from sklearn.model_selection import train_test_split, KFold
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb

print("Starting training of Stochastic Boosting Regressor...", flush=True)

FEATURE_NAMES = [
    "allelectrons_Total", "density_Total", "allelectrons_Average",
    "val_e_Average", "atomicweight_Average", "ionenergy_Average",
    "el_neg_chi_Average", "R_vdw_element_Average", "R_cov_element_Average",
    "zaratio_Average", "density_Average"
]
TARGET = "Hardness"
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models")
os.makedirs(MODELS_DIR, exist_ok=True)

print("Loading data...", flush=True)
df = pd.read_csv("train.csv")
if "id" in df.columns:
    df = df.drop(columns=["id"])

df = df.dropna(subset=[TARGET])
df = df[~(df[FEATURE_NAMES] == 0).all(axis=1)].reset_index(drop=True)

for col in FEATURE_NAMES:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df[col] >= Q1 - 3.0 * IQR) & (df[col] <= Q3 + 3.0 * IQR)].reset_index(drop=True)

print(f"Clean dataset: {len(df)} rows", flush=True)

# 3. Feature engineering
def safe_div(a, b):
    return a / (b + 1e-8)

def safe_log1p(x):
    x = np.asarray(x, dtype=float)
    return np.where(x > -1, np.log1p(np.maximum(x, -0.999999)), np.nan)

def add_engineered_features(data):
    data = data.copy()
    cols = data.columns.tolist()

    if {"allelectrons_Total", "allelectrons_Average"}.issubset(cols):
        data["n_atoms_proxy"] = safe_div(data["allelectrons_Total"], data["allelectrons_Average"])

    if {"density_Total", "density_Average"}.issubset(cols):
        data["density_ratio_total_to_avg"] = safe_div(data["density_Total"], data["density_Average"])
        data["density_diff_total_minus_avg"] = data["density_Total"] - data["density_Average"]

    if {"R_vdw_element_Average", "R_cov_element_Average"}.issubset(cols):
        data["radius_ratio_vdw_to_cov"] = safe_div(data["R_vdw_element_Average"], data["R_cov_element_Average"])
        data["radius_diff_vdw_minus_cov"] = data["R_vdw_element_Average"] - data["R_cov_element_Average"]

    if {"val_e_Average", "allelectrons_Average"}.issubset(cols):
        data["valence_to_all_e_ratio"] = safe_div(data["val_e_Average"], data["allelectrons_Average"])

    if {"ionenergy_Average", "el_neg_chi_Average"}.issubset(cols):
        data["ionenergy_x_eneg"] = data["ionenergy_Average"] * data["el_neg_chi_Average"]
        data["ionenergy_div_eneg"] = safe_div(data["ionenergy_Average"], data["el_neg_chi_Average"])

    if {"atomicweight_Average", "density_Average"}.issubset(cols):
        data["atomicweight_x_densityavg"] = data["atomicweight_Average"] * data["density_Average"]
        data["atomicweight_div_densityavg"] = safe_div(data["atomicweight_Average"], data["density_Average"])

    if {"zaratio_Average", "val_e_Average"}.issubset(cols):
        data["zaratio_x_valence"] = data["zaratio_Average"] * data["val_e_Average"]

    if {"zaratio_Average", "el_neg_chi_Average"}.issubset(cols):
        data["zaratio_x_eneg"] = data["zaratio_Average"] * data["el_neg_chi_Average"]

    for c in FEATURE_NAMES:
        if c in data.columns:
            data[f"log1p_{c}"] = safe_log1p(data[c])

    return data

df_eng = add_engineered_features(df)
X_all = df_eng.drop(columns=[TARGET])
y = df[TARGET]

print("Performing feature selection...", flush=True)
imputer_initial = SimpleImputer(strategy="median")
X_all_imp = imputer_initial.fit_transform(X_all)

selector_model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=6,
    random_state=42
)
selector_model.fit(X_all_imp, y)

importances = selector_model.feature_importances_
indices = np.argsort(importances)[::-1][:15]
selected_features = [X_all.columns[i] for i in indices]
print(f"Top 15 selected features: {selected_features}", flush=True)

X_sel = X_all[selected_features].copy()

print("\nTraining stochastic model folds for variance calibration...", flush=True)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof_mean = np.zeros(len(df))
oof_boosted = np.zeros(len(df))
oof_log_var_pred = np.zeros(len(df))
eps = 1e-6

for fold, (tr_idx, va_idx) in enumerate(kf.split(X_sel, y), 1):
    X_tr = X_sel.iloc[tr_idx].copy()
    X_va = X_sel.iloc[va_idx].copy()
    y_tr = y.iloc[tr_idx].values
    y_va = y.iloc[va_idx].values

    imp = SimpleImputer(strategy="median")
    X_tr_p = imp.fit_transform(X_tr)
    X_va_p = imp.transform(X_va)

    mean_model = xgb.XGBRegressor(
        n_estimators=150, max_depth=6, learning_rate=0.05, random_state=42
    )
    mean_model.fit(X_tr_p, y_tr)
    pred_mean = mean_model.predict(X_va_p)
    oof_mean[va_idx] = pred_mean

    y_res_tr = y_tr - mean_model.predict(X_tr_p)
    res_model = xgb.XGBRegressor(
        n_estimators=150, max_depth=6, learning_rate=0.05, random_state=42
    )
    res_model.fit(X_tr_p, y_res_tr)
    pred_res = res_model.predict(X_va_p)
    oof_boosted[va_idx] = pred_mean + pred_res

    y_boosted_tr = mean_model.predict(X_tr_p) + res_model.predict(X_tr_p)
    y_sigma_tr = np.log((y_tr - y_boosted_tr) ** 2 + eps)
    
    sigma_model = xgb.XGBRegressor(
        n_estimators=150, max_depth=5, learning_rate=0.05, random_state=42
    )
    sigma_model.fit(X_tr_p, y_sigma_tr)
    oof_log_var_pred[va_idx] = sigma_model.predict(X_va_p)

oof_sigma_raw = np.sqrt(np.exp(oof_log_var_pred))

def interval_metrics(y_true, mu, sigma, z=1.96):
    sigma = np.maximum(sigma, 1e-6)
    low = mu - z * sigma
    high = mu + z * sigma
    coverage = np.mean((y_true >= low) & (y_true <= high))
    avg_width = np.mean(high - low)
    return coverage, avg_width

candidate_scales = np.linspace(0.5, 3.5, 301)
best_scale = 1.0
best_gap = 1.0

for s in candidate_scales:
    cov, _ = interval_metrics(y.values, oof_boosted, oof_sigma_raw * s, z=1.96)
    gap = abs(cov - 0.95)
    if gap < best_gap:
        best_gap = gap
        best_scale = s

print(f"Optimal uncertainty scale factor: {best_scale:.4f}", flush=True)

oof_sigma_cal = oof_sigma_raw * best_scale
cov68, width68 = interval_metrics(y.values, oof_boosted, oof_sigma_cal, z=1.00)
cov95, width95 = interval_metrics(y.values, oof_boosted, oof_sigma_cal, z=1.96)

r2_mean = r2_score(y, oof_mean)
r2_boosted = r2_score(y, oof_boosted)
rmse_boosted = np.sqrt(mean_squared_error(y, oof_boosted))
mae_boosted = mean_absolute_error(y, oof_boosted)

print(f"OOF Mean R2: {r2_mean:.4f}", flush=True)
print(f"OOF Boosted R2: {r2_boosted:.4f}", flush=True)
print(f"OOF Boosted RMSE: {rmse_boosted:.4f}", flush=True)
print(f"68% Interval Coverage: {cov68:.2%} (avg width: {width68:.3f})", flush=True)
print(f"95% Interval Coverage: {cov95:.2%} (avg width: {width95:.3f})", flush=True)

print("\nTraining final models on full dataset...", flush=True)
final_imputer = SimpleImputer(strategy="median")
X_sel_p = pd.DataFrame(
    final_imputer.fit_transform(X_sel),
    columns=selected_features,
    index=X_sel.index
)

final_mean_model = xgb.XGBRegressor(
    n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42
)
final_mean_model.fit(X_sel_p, y)

y_res_final = y - final_mean_model.predict(X_sel_p)
final_residual_model = xgb.XGBRegressor(
    n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42
)
final_residual_model.fit(X_sel_p, y_res_final)

y_boosted_final = final_mean_model.predict(X_sel_p) + final_residual_model.predict(X_sel_p)
y_sigma_final = np.log((y - y_boosted_final) ** 2 + eps)
final_sigma_model = xgb.XGBRegressor(
    n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42
)
final_sigma_model.fit(X_sel_p, y_sigma_final)

mean_model_path = os.path.join(MODELS_DIR, "stochastic_mean_model.json")
residual_model_path = os.path.join(MODELS_DIR, "stochastic_residual_model.json")
sigma_model_path = os.path.join(MODELS_DIR, "stochastic_sigma_model.json")
preprocessor_path = os.path.join(MODELS_DIR, "stochastic_preprocessor.joblib")
metrics_path = os.path.join(MODELS_DIR, "stochastic_metrics.json")

final_mean_model.save_model(mean_model_path)
final_residual_model.save_model(residual_model_path)
final_sigma_model.save_model(sigma_model_path)

joblib.dump(
    {
        "feature_cols": selected_features,
        "imputer": final_imputer,
        "sigma_scale": float(best_scale),
        "selected_features": selected_features
    },
    preprocessor_path
)

metrics = {
    "oof_r2_mean": float(r2_mean),
    "oof_r2_boosted": float(r2_boosted),
    "oof_rmse": float(rmse_boosted),
    "oof_mae": float(mae_boosted),
    "coverage_68": float(cov68),
    "coverage_95": float(cov95),
    "avg_width_68": float(width68),
    "avg_width_95": float(width95),
    "sigma_scale": float(best_scale)
}

with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

print("\nAll stochastic model components successfully trained and saved!", flush=True)
print(f"Saved: {mean_model_path}")
print(f"Saved: {residual_model_path}")
print(f"Saved: {sigma_model_path}")
print(f"Saved: {preprocessor_path}")
print("SUCCESS!", flush=True)
