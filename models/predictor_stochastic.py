import numpy as np
import pandas as pd
import joblib
import os
import xgboost as xgb

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_models")

BASE_FEATURES = [
    "allelectrons_Total", "density_Total", "allelectrons_Average",
    "val_e_Average", "atomicweight_Average", "ionenergy_Average",
    "el_neg_chi_Average", "R_vdw_element_Average", "R_cov_element_Average",
    "zaratio_Average", "density_Average",
]


def _safe_div(a, b):
    return a / (b + 1e-8)


def _safe_log1p(x):
    x = np.asarray(x, dtype=float)
    return np.where(x > -1, np.log1p(np.maximum(x, -0.999999)), np.nan)


def _add_engineered_features(data):
    data = data.copy()
    cols = data.columns.tolist()

    if {"allelectrons_Total", "allelectrons_Average"}.issubset(cols):
        data["n_atoms_proxy"] = _safe_div(data["allelectrons_Total"], data["allelectrons_Average"])

    if {"density_Total", "density_Average"}.issubset(cols):
        data["density_ratio_total_to_avg"] = _safe_div(data["density_Total"], data["density_Average"])
        data["density_diff_total_minus_avg"] = data["density_Total"] - data["density_Average"]

    if {"R_vdw_element_Average", "R_cov_element_Average"}.issubset(cols):
        data["radius_ratio_vdw_to_cov"] = _safe_div(data["R_vdw_element_Average"], data["R_cov_element_Average"])
        data["radius_diff_vdw_minus_cov"] = data["R_vdw_element_Average"] - data["R_cov_element_Average"]

    if {"val_e_Average", "allelectrons_Average"}.issubset(cols):
        data["valence_to_all_e_ratio"] = _safe_div(data["val_e_Average"], data["allelectrons_Average"])

    if {"ionenergy_Average", "el_neg_chi_Average"}.issubset(cols):
        data["ionenergy_x_eneg"] = data["ionenergy_Average"] * data["el_neg_chi_Average"]
        data["ionenergy_div_eneg"] = _safe_div(data["ionenergy_Average"], data["el_neg_chi_Average"])

    if {"atomicweight_Average", "density_Average"}.issubset(cols):
        data["atomicweight_x_densityavg"] = data["atomicweight_Average"] * data["density_Average"]
        data["atomicweight_div_densityavg"] = _safe_div(data["atomicweight_Average"], data["density_Average"])

    if {"zaratio_Average", "val_e_Average"}.issubset(cols):
        data["zaratio_x_valence"] = data["zaratio_Average"] * data["val_e_Average"]

    if {"zaratio_Average", "el_neg_chi_Average"}.issubset(cols):
        data["zaratio_x_eneg"] = data["zaratio_Average"] * data["el_neg_chi_Average"]

    for c in BASE_FEATURES:
        if c in data.columns:
            data[f"log1p_{c}"] = _safe_log1p(data[c])

    return data


class StochasticPredictor:
    def __init__(self):
        self.mean_model = None
        self.residual_model = None
        self.sigma_model = None
        self.bundle = None
        self.loaded = False

    def load(self):
        if self.loaded:
            return

        mean_path = os.path.join(MODELS_DIR, "stochastic_mean_model.json")
        residual_path = os.path.join(MODELS_DIR, "stochastic_residual_model.json")
        sigma_path = os.path.join(MODELS_DIR, "stochastic_sigma_model.json")
        preprocessor_path = os.path.join(MODELS_DIR, "stochastic_preprocessor.joblib")

        if not (os.path.exists(mean_path) and os.path.exists(preprocessor_path)):
            raise FileNotFoundError("Stochastic model artifacts not found. Run models/train_stochastic.py first.")

        self.mean_model = xgb.XGBRegressor()
        self.mean_model.load_model(mean_path)

        self.residual_model = xgb.XGBRegressor()
        self.residual_model.load_model(residual_path)

        self.sigma_model = xgb.XGBRegressor()
        self.sigma_model.load_model(sigma_path)

        self.bundle = joblib.load(preprocessor_path)
        self.loaded = True

    def predict(self, feature_values: dict) -> dict:
        self.load()

        feature_cols = self.bundle["feature_cols"]
        imputer = self.bundle["imputer"]
        sigma_scale = self.bundle["sigma_scale"]

        raw_df = pd.DataFrame([{f: feature_values.get(f, 0.0) for f in BASE_FEATURES}])
        df_eng = _add_engineered_features(raw_df)

        X_inf = df_eng[feature_cols].copy()
        X_inf_p = pd.DataFrame(
            imputer.transform(X_inf),
            columns=feature_cols,
            index=X_inf.index,
        )

        mu0 = float(self.mean_model.predict(X_inf_p)[0])
        rhat = float(self.residual_model.predict(X_inf_p)[0])
        mu = max(0.0, min(10.0, mu0 + rhat))

        log_var = float(self.sigma_model.predict(X_inf_p)[0])
        sigma = float(np.sqrt(np.exp(log_var)) * sigma_scale)

        return {
            "mean": round(mu, 2),
            "sigma": round(sigma, 3),
            "lower_68": round(max(0.0, mu - 1.0 * sigma), 2),
            "upper_68": round(min(10.0, mu + 1.0 * sigma), 2),
            "lower_95": round(max(0.0, mu - 1.96 * sigma), 2),
            "upper_95": round(min(10.0, mu + 1.96 * sigma), 2),
        }

    def predict_batch(self, df_input: pd.DataFrame) -> tuple:
        self.load()
        feature_cols = self.bundle["feature_cols"]
        imputer = self.bundle["imputer"]
        sigma_scale = self.bundle["sigma_scale"]

        df_inf = _add_engineered_features(df_input.copy())

        for c in feature_cols:
            if c not in df_inf.columns:
                df_inf[c] = np.nan

        X_inf = df_inf[feature_cols].copy()
        X_inf_p = pd.DataFrame(
            imputer.transform(X_inf),
            columns=feature_cols,
            index=X_inf.index,
        )

        mu0 = self.mean_model.predict(X_inf_p)
        rhat = self.residual_model.predict(X_inf_p)
        mu = np.clip(mu0 + rhat, 0.0, 10.0)

        log_var = self.sigma_model.predict(X_inf_p)
        sigma = np.sqrt(np.exp(log_var)) * sigma_scale

        return mu, sigma
