import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.helpers import (
    FEATURE_NAMES, FEATURE_DESCRIPTIONS, TARGET, MOHS_REFERENCE,
    MODELS_DIR, hardness_to_mineral, ensure_dirs,
)
from utils.chemistry import parse_formula, calculate_properties, ELEMENT_DATA
from data.data_pipeline import load_minerals_data
from data.minerals_real_pipeline import (
    REAL_FEATURE_NAMES, CLASSIFIER_FEATURE_NAMES,
    CRYSTAL_SYSTEM_MAP, CRYSTAL_LABELS, get_feature_description,
    build_real_feature_matrix,
)
from models.trainer import load_trained_models, load_metrics, load_best_model_name
from models.predictor import predict, load_scaler, load_feature_bounds, load_feature_medians
from models.predictor_stochastic import StochasticPredictor
from models.train_real import (
    load_real_models, load_real_scaler, load_real_imputer,
    load_real_cv_metrics, predict_real,
)
from models.crystal_classifier import (
    load_crystal_classifier, load_crystal_clf_metrics,
    predict_crystal_system,
)
from modules.whatif_simulator import simulate, generate_trend_data
from modules.explainability import get_feature_importance, generate_insights, compute_local_shap

try:
    from modules.inverse_design import inverse_design, DEAP_AVAILABLE
except ImportError:
    DEAP_AVAILABLE = False

st.set_page_config(
    page_title="Mohs Hardness Prediction Platform",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

    .stApp { background-color: #0d0f18; color: #c9d1d9; }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'IBM Plex Sans', sans-serif;
        font-weight: 600;
        letter-spacing: -0.3px;
        color: #e6edf3;
    }

    [data-testid="stSidebar"] {
        background-color: #090b13;
        border-right: 1px solid #1c2030;
    }

    [data-testid="stSidebar"] * { font-size: 0.9rem; }

    .page-title {
        font-size: 1.75rem;
        font-weight: 600;
        color: #e6edf3;
        margin-bottom: 4px;
        letter-spacing: -0.5px;
    }

    .page-subtitle {
        color: #6e7f96;
        font-size: 0.9rem;
        font-weight: 400;
        margin-bottom: 20px;
    }

    .rule { height: 1px; background: #1c2030; margin: 20px 0; border: none; }

    .accent-bar {
        height: 3px;
        background: linear-gradient(90deg, #3b5bdb 0%, #6741d9 100%);
        border-radius: 2px;
        margin-bottom: 22px;
    }

    .result-box {
        background: #111520;
        border: 1px solid #2b3b5c;
        border-radius: 10px;
        padding: 26px 24px;
        text-align: center;
    }

    .result-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 3.5rem;
        font-weight: 500;
        color: #69db7c;
        line-height: 1.0;
    }

    .result-label {
        font-size: 1rem;
        color: #8db2a3;
        font-weight: 500;
        margin-top: 6px;
        margin-bottom: 10px;
    }

    .result-meta {
        font-size: 0.82rem;
        color: #6e7f96;
        border-top: 1px solid #1c2030;
        padding-top: 12px;
        margin-top: 12px;
        font-family: 'IBM Plex Mono', monospace;
    }

    .info-card {
        background: #111520;
        border: 1px solid #1c2030;
        border-radius: 8px;
        padding: 18px;
        margin-bottom: 12px;
    }

    .callout-real {
        background: #0d1f12;
        border: 1px solid #2d6a4f;
        border-left: 4px solid #2f9e44;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 14px;
        font-size: 0.88rem;
        color: #b7e4c7;
    }

    .callout-synthetic {
        background: #1a1225;
        border: 1px solid #5c3d8f;
        border-left: 4px solid #7950f2;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 14px;
        font-size: 0.88rem;
        color: #d0bfff;
    }

    .callout-warn {
        background: #1f1708;
        border: 1px solid #7d5a0a;
        border-left: 4px solid #f08c00;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 14px;
        font-size: 0.88rem;
        color: #ffc078;
    }

    .section-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #6e7f96;
        margin-bottom: 10px;
    }

    .crystal-badge {
        display: inline-block;
        background: #1c2a3a;
        border: 1px solid #2e4a6a;
        border-radius: 4px;
        padding: 4px 10px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.85rem;
        color: #74c0fc;
        margin: 4px 2px;
    }
</style>
""", unsafe_allow_html=True)


def init_session():
    defaults = {
        "models_trained": False,
        "models": {},
        "scaler": None,
        "feature_bounds": {},
        "feature_medians": {},
        "metrics": {},
        "best_model": "",
        "X_train": None,
        "last_prediction": None,
        "real_models": {},
        "real_scaler": None,
        "real_imputer": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="IBM Plex Sans", color="#6e7f96"),
    margin=dict(l=40, r=40, t=50, b=40),
)


def create_gauge(value, title="Predicted Hardness"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"font": {"size": 38, "color": "#69db7c", "family": "IBM Plex Mono"}, "suffix": " Mohs"},
        title={"text": title, "font": {"size": 13, "color": "#6e7f96", "family": "IBM Plex Sans"}},
        gauge={
            "axis": {"range": [0, 10], "tickwidth": 1, "tickcolor": "#3d4556",
                     "tickvals": list(range(11))},
            "bar": {"color": "#2f9e44", "thickness": 0.22},
            "bgcolor": "rgba(255,255,255,0.02)",
            "borderwidth": 1,
            "bordercolor": "#1c2030",
            "steps": [
                {"range": [0, 3.0], "color": "rgba(220, 53, 69, 0.06)"},
                {"range": [3.0, 6.0], "color": "rgba(230, 175, 46, 0.06)"},
                {"range": [6.0, 8.5], "color": "rgba(59, 91, 219, 0.06)"},
                {"range": [8.5, 10.0], "color": "rgba(47, 158, 68, 0.06)"},
            ]
        },
    ))
    fig.update_layout(height=230, **PLOTLY_LAYOUT)
    return fig


@st.cache_resource
def load_all_models():
    ensure_dirs()

    from models.trainer import load_trained_models, load_metrics, load_best_model_name
    from models.predictor import load_scaler, load_feature_bounds, load_feature_medians

    synth_models = load_trained_models()
    synth_metrics = load_metrics()
    synth_best = load_best_model_name()
    synth_scaler = load_scaler()
    feature_bounds = load_feature_bounds()
    feature_medians = load_feature_medians()

    from data.data_pipeline import load_training_data, clean_data, engineer_features, ALL_FEATURE_NAMES
    df = clean_data(load_training_data())
    df_eng = engineer_features(df[FEATURE_NAMES])
    X_bg = synth_scaler.transform(df_eng[ALL_FEATURE_NAMES].values[:500])

    stochastic = StochasticPredictor()
    stochastic.load()
    stochastic_metrics = {}
    st_path = os.path.join(MODELS_DIR, "stochastic_metrics.json")
    if os.path.exists(st_path):
        with open(st_path) as f:
            stochastic_metrics = json.load(f)

    real_models_loaded = {}
    real_scaler_loaded = None
    real_imputer_loaded = None
    real_cv_metrics = {}
    real_available = os.path.exists(os.path.join(MODELS_DIR, "real_random_forest.pkl"))
    if real_available:
        real_models_loaded = load_real_models()
        real_scaler_loaded = load_real_scaler()
        real_imputer_loaded = load_real_imputer()
        real_cv_metrics = load_real_cv_metrics()

    crystal_clf = None
    crystal_clf_scaler = None
    crystal_clf_imputer = None
    crystal_clf_le = None
    crystal_clf_metrics = {}
    crystal_available = os.path.exists(os.path.join(MODELS_DIR, "crystal_classifier.pkl"))
    if crystal_available:
        crystal_clf, crystal_clf_scaler, crystal_clf_imputer, crystal_clf_le = load_crystal_classifier()
        crystal_clf_metrics = load_crystal_clf_metrics()

    return {
        "synth_models": synth_models,
        "synth_metrics": synth_metrics,
        "synth_best": synth_best,
        "synth_scaler": synth_scaler,
        "feature_bounds": feature_bounds,
        "feature_medians": feature_medians,
        "X_bg": X_bg,
        "stochastic": stochastic,
        "stochastic_metrics": stochastic_metrics,
        "real_models": real_models_loaded,
        "real_scaler": real_scaler_loaded,
        "real_imputer": real_imputer_loaded,
        "real_cv_metrics": real_cv_metrics,
        "real_available": real_available,
        "crystal_clf": crystal_clf,
        "crystal_clf_scaler": crystal_clf_scaler,
        "crystal_clf_imputer": crystal_clf_imputer,
        "crystal_clf_le": crystal_clf_le,
        "crystal_clf_metrics": crystal_clf_metrics,
        "crystal_available": crystal_available,
    }


with st.spinner("Loading models..."):
    try:
        mdl = load_all_models()
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()


@st.cache_data
def load_processed_minerals():
    path = "data/processed_minerals.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def get_mineral_predictions(_models, _scaler):
    minerals_df = load_processed_minerals()
    if minerals_df is None or len(minerals_df) == 0:
        return None
    from data.data_pipeline import engineer_features, ALL_FEATURE_NAMES
    X_raw = minerals_df[FEATURE_NAMES].copy()
    X_eng = engineer_features(X_raw)
    X_scaled = _scaler.transform(X_eng[ALL_FEATURE_NAMES].values)
    preds = {}
    for name, model in _models.items():
        preds[name] = np.clip(model.predict(X_scaled), 0.0, 10.0)
    ensemble = np.mean([preds[n] for n in _models], axis=0)
    df_pred = minerals_df.copy()
    df_pred["Predicted Hardness"] = np.round(ensemble, 2)
    for name in _models:
        df_pred[f"Pred_{name}"] = np.round(preds[name], 2)
    return df_pred


minerals_pred_df = get_mineral_predictions(mdl["synth_models"], mdl["synth_scaler"])


with st.sidebar:
    st.markdown('<p style="font-size:1.1rem; font-weight:600; color:#e6edf3; margin-bottom:2px;">Mohs Hardness Platform</p>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:0.78rem; color:#6e7f96; margin-bottom:14px;">Materials Science — ID5030</p>', unsafe_allow_html=True)
    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)

    mode = st.sidebar.radio(
        "Navigation",
        [
            "Prediction",
            "Crystal System Predictor",
            "Inverse Design",
            "Sensitivity Analysis",
            "Feature Explainability",
            "Minerals Database",
            "Model Performance",
        ],
        index=0,
    )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown('<p class="section-label">Model Metrics</p>', unsafe_allow_html=True)

    if mdl["real_available"]:
        with st.expander("Real Mineral Model (CV)", expanded=True):
            for mname, m in mdl["real_cv_metrics"].items():
                if mname == "Ensemble":
                    st.metric(f"Ensemble CV R2", f"{m['cv_r2']:.3f}")
                    st.metric(f"Ensemble CV RMSE", f"{m['cv_rmse']:.3f}")

    if mdl["stochastic_metrics"]:
        with st.expander("Probabilistic Boosting", expanded=False):
            c1, c2 = st.columns(2)
            c1.metric("OOF R2", f"{mdl['stochastic_metrics']['oof_r2_boosted']:.3f}")
            c2.metric("OOF RMSE", f"{mdl['stochastic_metrics']['oof_rmse']:.3f}")

    for name, m in mdl["synth_metrics"].items():
        with st.expander(f"{name} (synthetic)", expanded=False):
            c1, c2 = st.columns(2)
            c1.metric("R2", f"{m['r2']:.3f}")
            c2.metric("RMSE", f"{m['rmse']:.3f}")

    if mdl["crystal_available"]:
        st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
        st.markdown('<p class="section-label">Crystal Classifier</p>', unsafe_allow_html=True)
        cm = mdl["crystal_clf_metrics"]
        if cm:
            st.metric("CV Accuracy", f"{cm.get('cv_accuracy', 0):.3f}")
            st.caption(f"Majority baseline: {cm.get('majority_baseline', 0):.3f}")

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown('<p class="section-label">Mohs Scale Reference</p>', unsafe_allow_html=True)
    for h, mineral in MOHS_REFERENCE.items():
        st.markdown(
            f'<span style="font-family: IBM Plex Mono; font-size:0.82rem; color:#4dabf7;">{h}</span>'
            f'<span style="color:#6e7f96; font-size:0.82rem;"> — {mineral}</span>',
            unsafe_allow_html=True
        )

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.caption("ID5030 — Machine Learning in Science and Applications")


if mode == "Prediction":
    st.markdown('<p class="page-title">Hardness Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Enter a chemical formula or set descriptors manually to obtain a hardness estimate.</p>', unsafe_allow_html=True)
    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)

    col_sel1, _ = st.columns([2, 1])
    with col_sel1:
        model_opts = ["Probabilistic Boosting Regressor", "Deterministic Ensemble (Synthetic)"]
        if mdl["real_available"]:
            model_opts.insert(0, "Real Mineral Model (RF/XGB, 637 experimental samples)")
        model_selection = st.selectbox("Prediction method", model_opts, index=0)

    if "Real Mineral" in model_selection:
        st.markdown('<div class="callout-real">Using models trained on 637 experimental Mohs hardness values from the Minerals Database. Features include crystal structure, specific gravity, and molar volume in addition to composition descriptors. Evaluated via 5-fold cross-validation.</div>', unsafe_allow_html=True)
    elif "Probabilistic" in model_selection:
        st.markdown('<div class="callout-synthetic">Probabilistic Boosting Regressor trained on synthetic (GAN-generated) data. Provides calibrated uncertainty intervals but predictions reflect the synthetic distribution.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="callout-synthetic">Deterministic ensemble trained on 10,407 synthetic samples. Suitable for relative comparisons but not validated against experimental data.</div>', unsafe_allow_html=True)

    input_tabs = st.tabs(["Formula Input", "Manual Descriptors"])

    feature_values = {}
    formula_success = False

    with input_tabs[0]:
        col_f1, col_f2 = st.columns([3, 2])
        with col_f1:
            st.markdown("#### Formula")
            formula_input = st.text_input(
                "Chemical formula",
                value="SiO2",
                help="Standard formulas: SiO2, Al2O3, Ca(CO3), Fe2O3, CaF2, etc.",
                key="formula_text_input",
            )

            composition = parse_formula(formula_input)
            if composition:
                st.success(f"Parsed: {', '.join([f'{k}: {v}' for k, v in composition.items()])}")
                calculated_props = calculate_properties(composition, default_density=None)

                st.markdown("#### Bulk density")
                estimated_dens = calculated_props["density_Average"] * 3.0
                compound_density = st.number_input(
                    "Density (g/cm3)",
                    min_value=0.1, max_value=22.0,
                    value=float(estimated_dens), step=0.1,
                    help="Bulk crystalline density. Replace the estimate with a measured value where available.",
                )

                final_props = calculate_properties(composition, default_density=compound_density)
                feature_values = final_props
                formula_success = True

                if "Real Mineral" in model_selection:
                    st.markdown("#### Additional descriptors (for real mineral model)")
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        specific_gravity = st.number_input(
                            "Specific Gravity", min_value=0.1, max_value=15.0,
                            value=float(compound_density), step=0.1,
                            help="Usually equal to or close to density in g/cm3.",
                        )
                    with c2:
                        crystal_input = st.selectbox(
                            "Crystal Structure",
                            options=[(k, v) for k, v in CRYSTAL_LABELS.items()],
                            format_func=lambda x: x[1],
                            index=1,
                        )
                    with c3:
                        molar_mass_est = sum(
                            ELEMENT_DATA[sym]["atomic_weight"] * cnt
                            for sym, cnt in composition.items() if sym in ELEMENT_DATA
                        )
                        molar_mass = st.number_input(
                            "Molar Mass (g/mol)", min_value=1.0, max_value=5000.0,
                            value=float(round(molar_mass_est, 2)), step=1.0,
                        )
                    feature_values["Specific_Gravity"] = specific_gravity
                    feature_values["Crystal_Structure"] = float(crystal_input[0])
                    feature_values["Molar_Mass"] = molar_mass
                    feature_values["Molar_Volume"] = molar_mass / compound_density if compound_density > 0 else 10.0
                    feature_values["ionenergy_max"] = max(
                        (ELEMENT_DATA[s]["ionenergy"] for s in composition if s in ELEMENT_DATA), default=0.0
                    )
                    feature_values["el_neg_chi_range"] = (
                        max((ELEMENT_DATA[s]["el_neg_chi"] for s in composition if s in ELEMENT_DATA and ELEMENT_DATA[s]["el_neg_chi"] > 0), default=0.0) -
                        min((ELEMENT_DATA[s]["el_neg_chi"] for s in composition if s in ELEMENT_DATA and ELEMENT_DATA[s]["el_neg_chi"] > 0), default=0.0)
                    )
                    feature_values["density_elem_Average"] = calculated_props["density_Average"]
                    feature_values["valence_Average"] = calculated_props.get("val_e_Average", 4.0)
                    feature_values["n_elements"] = float(len(composition))
                    feature_values["allelectrons_Total"] = calculated_props["allelectrons_Total"]
                    feature_values["allelectrons_Average"] = calculated_props["allelectrons_Average"]
                    feature_values["atomicweight_Average"] = calculated_props["atomicweight_Average"]
                    feature_values["ionenergy_Average"] = calculated_props["ionenergy_Average"]
                    feature_values["el_neg_chi_Average"] = calculated_props["el_neg_chi_Average"]
                    feature_values["R_vdw_Average"] = calculated_props["R_vdw_element_Average"]
                    feature_values["R_cov_Average"] = calculated_props["R_cov_element_Average"]
                    feature_values["zaratio_Average"] = calculated_props["zaratio_Average"]

                with st.expander("Computed descriptors", expanded=False):
                    df_features = pd.DataFrame([
                        {"Descriptor": k, "Value": f"{v:.4f}", "Description": FEATURE_DESCRIPTIONS.get(k, "")}
                        for k, v in final_props.items()
                    ])
                    st.dataframe(df_features, use_container_width=True, hide_index=True)
            else:
                st.warning("Enter a valid chemical formula.")

        with col_f2:
            st.markdown("#### Result")
            if formula_success:
                if st.button("Run prediction", use_container_width=True, type="primary"):
                    with st.spinner("Computing..."):
                        if "Real Mineral" in model_selection:
                            result = predict_real(
                                feature_values,
                                mdl["real_models"],
                                mdl["real_scaler"],
                                mdl["real_imputer"],
                            )
                            st.session_state.last_prediction = {
                                "source": f"Formula: {formula_input}",
                                "type": "real",
                                "result": result,
                            }
                        elif "Probabilistic" in model_selection:
                            result = mdl["stochastic"].predict(feature_values)
                            st.session_state.last_prediction = {
                                "source": f"Formula: {formula_input}",
                                "type": "stochastic",
                                "result": result,
                            }
                        else:
                            result = predict(feature_values, mdl["synth_models"], mdl["synth_scaler"])
                            st.session_state.last_prediction = {
                                "source": f"Formula: {formula_input}",
                                "type": "ensemble",
                                "result": result,
                            }

                if st.session_state.last_prediction and st.session_state.last_prediction["source"].startswith("Formula"):
                    pred_data = st.session_state.last_prediction["result"]
                    pred_type = st.session_state.last_prediction["type"]

                    if pred_type == "stochastic":
                        st.plotly_chart(create_gauge(pred_data["mean"]), use_container_width=True)
                        mu = pred_data["mean"]
                        sigma = pred_data["sigma"]
                        x_vals = np.linspace(max(0.0, mu - 3.5 * sigma), min(10.0, mu + 3.5 * sigma), 200)
                        pdf = 1.0 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x_vals - mu) / sigma) ** 2)
                        fig_pdf = go.Figure()
                        ci_x = np.linspace(pred_data["lower_95"], pred_data["upper_95"], 100)
                        ci_pdf = 1.0 / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((ci_x - mu) / sigma) ** 2)
                        fig_pdf.add_trace(go.Scatter(x=np.concatenate([ci_x, ci_x[::-1]]), y=np.concatenate([ci_pdf, np.zeros_like(ci_x)]), fill="toself", fillcolor="rgba(47, 158, 68, 0.12)", line=dict(color="rgba(0,0,0,0)"), name="95% CI"))
                        fig_pdf.add_trace(go.Scatter(x=x_vals, y=pdf, mode="lines", name="Density", line=dict(color="#69db7c", width=2)))
                        fig_pdf.update_layout(title="Hardness probability distribution", xaxis_title="Hardness (Mohs)", yaxis_title="Density", height=200, **PLOTLY_LAYOUT)
                        st.plotly_chart(fig_pdf, use_container_width=True)
                        st.markdown(f'<div class="result-box"><div class="result-value">{pred_data["mean"]}</div><div class="result-label">{hardness_to_mineral(pred_data["mean"])}</div><div class="result-meta">sigma: {pred_data["sigma"]:.3f} | 95% CI: [{pred_data["lower_95"]}, {pred_data["upper_95"]}]</div></div>', unsafe_allow_html=True)
                    elif pred_type == "real":
                        st.plotly_chart(create_gauge(pred_data["prediction"], "Real Mineral Model"), use_container_width=True)
                        st.markdown(f'<div class="result-box"><div class="result-value">{pred_data["prediction"]}</div><div class="result-label">{hardness_to_mineral(pred_data["prediction"])}</div><div class="result-meta">uncertainty: {pred_data["uncertainty"]:.3f} | 95% CI: [{pred_data["confidence_interval"][0]}, {pred_data["confidence_interval"][1]}]</div></div>', unsafe_allow_html=True)
                        st.markdown("**Per-model predictions:**")
                        for mname, mp in pred_data["individual"].items():
                            st.progress(mp / 10.0, text=f"{mname}: {mp} Mohs")
                    else:
                        st.plotly_chart(create_gauge(pred_data["prediction"]), use_container_width=True)
                        st.markdown(f'<div class="result-box"><div class="result-value">{pred_data["prediction"]}</div><div class="result-label">{hardness_to_mineral(pred_data["prediction"])}</div><div class="result-meta">uncertainty: {pred_data["uncertainty"]:.3f} | 95% CI: [{pred_data["confidence_interval"][0]}, {pred_data["confidence_interval"][1]}]</div></div>', unsafe_allow_html=True)

    with input_tabs[1]:
        col_man1, col_man2 = st.columns([2, 1])
        with col_man1:
            st.markdown("#### Descriptors")
            cols = st.columns(3)
            manual_features = {}
            for i, fname in enumerate(FEATURE_NAMES):
                col_idx = i % 3
                with cols[col_idx]:
                    bounds = mdl["feature_bounds"].get(fname, (0.0, 1000.0))
                    default = mdl["feature_medians"].get(fname, (bounds[0] + bounds[1]) / 2)
                    manual_features[fname] = st.number_input(
                        fname, min_value=float(bounds[0]), max_value=float(bounds[1]),
                        value=float(default), step=float((bounds[1] - bounds[0]) / 100),
                        help=FEATURE_DESCRIPTIONS.get(fname, fname), key=f"manual_{fname}",
                    )
        with col_man2:
            st.markdown("#### Result")
            if st.button("Run prediction", use_container_width=True, type="primary", key="manual_run"):
                with st.spinner("Computing..."):
                    if "Probabilistic" in model_selection:
                        result = mdl["stochastic"].predict(manual_features)
                        st.session_state.last_prediction = {"source": "Manual", "type": "stochastic", "result": result}
                    else:
                        result = predict(manual_features, mdl["synth_models"], mdl["synth_scaler"])
                        st.session_state.last_prediction = {"source": "Manual", "type": "ensemble", "result": result}

            if st.session_state.last_prediction and st.session_state.last_prediction["source"] == "Manual":
                pred_data = st.session_state.last_prediction["result"]
                pred_type = st.session_state.last_prediction["type"]
                if pred_type == "stochastic":
                    st.plotly_chart(create_gauge(pred_data["mean"]), use_container_width=True)
                    st.markdown(f'<div class="result-box"><div class="result-value">{pred_data["mean"]}</div><div class="result-label">{hardness_to_mineral(pred_data["mean"])}</div><div class="result-meta">sigma: {pred_data["sigma"]:.3f}</div></div>', unsafe_allow_html=True)
                else:
                    st.plotly_chart(create_gauge(pred_data["prediction"]), use_container_width=True)
                    st.markdown(f'<div class="result-box"><div class="result-value">{pred_data["prediction"]}</div><div class="result-label">{hardness_to_mineral(pred_data["prediction"])}</div><div class="result-meta">uncertainty: {pred_data["uncertainty"]:.3f}</div></div>', unsafe_allow_html=True)


elif mode == "Crystal System Predictor":
    st.markdown('<p class="page-title">Crystal System Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Predict the most likely crystal system for a compound from its composition alone — without prior structural information.</p>', unsafe_allow_html=True)
    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)

    if not mdl["crystal_available"]:
        st.error("Crystal classifier not found. Run: python models/crystal_classifier.py")
        st.stop()

    st.markdown("""
    <div class="callout-real">
    The classifier is trained on <b>all 3112 minerals</b> in the Minerals Database using experimentally
    assigned crystal systems. It learns which elemental compositions tend to crystallize in which symmetry class.
    This is a genuine materials informatics problem — crystal structure prediction from composition is still
    an active research area.
    </div>
    """, unsafe_allow_html=True)

    cm = mdl["crystal_clf_metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("CV Accuracy", f"{cm.get('cv_accuracy', 0):.1%}")
    c2.metric("Majority Baseline", f"{cm.get('majority_baseline', 0):.1%}")
    c3.metric("Training Samples", f"{cm.get('n_samples', 0)}")

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)

    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown("#### Input")
        formula_clf = st.text_input(
            "Chemical formula",
            value="SiO2",
            help="Enter any mineral formula. The classifier will estimate the most likely crystal system.",
            key="clf_formula",
        )

        composition_clf = parse_formula(formula_clf)
        clf_features = {}

        if composition_clf:
            st.success(f"Parsed: {', '.join([f'{k}: {v}' for k, v in composition_clf.items()])}")
            props = calculate_properties(composition_clf, default_density=None)
            molar_mass_est = sum(
                ELEMENT_DATA[s]["atomic_weight"] * c for s, c in composition_clf.items() if s in ELEMENT_DATA
            )

            clf_features["allelectrons_Total"] = props["allelectrons_Total"]
            clf_features["allelectrons_Average"] = props["allelectrons_Average"]
            clf_features["atomicweight_Average"] = props["atomicweight_Average"]
            clf_features["ionenergy_Average"] = props["ionenergy_Average"]
            clf_features["ionenergy_max"] = max(
                (ELEMENT_DATA[s]["ionenergy"] for s in composition_clf if s in ELEMENT_DATA), default=0.0
            )
            clf_features["el_neg_chi_Average"] = props["el_neg_chi_Average"]
            eneg_vals = [ELEMENT_DATA[s]["el_neg_chi"] for s in composition_clf if s in ELEMENT_DATA and ELEMENT_DATA[s]["el_neg_chi"] > 0]
            clf_features["el_neg_chi_range"] = (max(eneg_vals) - min(eneg_vals)) if len(eneg_vals) > 1 else 0.0
            clf_features["R_vdw_Average"] = props["R_vdw_element_Average"]
            clf_features["R_cov_Average"] = props["R_cov_element_Average"]
            clf_features["zaratio_Average"] = props["zaratio_Average"]
            clf_features["density_elem_Average"] = props["density_Average"]
            clf_features["valence_Average"] = props.get("val_e_Average", 4.0)
            clf_features["n_elements"] = float(len(composition_clf))
            clf_features["Molar_Mass"] = molar_mass_est
            clf_features["Molar_Volume"] = molar_mass_est / (props["density_Average"] * 3.0) if props["density_Average"] > 0 else 10.0

        if composition_clf and st.button("Predict crystal system", use_container_width=True, type="primary"):
            with st.spinner("Computing..."):
                result_clf = predict_crystal_system(
                    clf_features,
                    mdl["crystal_clf"],
                    mdl["crystal_clf_scaler"],
                    mdl["crystal_clf_imputer"],
                    mdl["crystal_clf_le"],
                )

            with col_r:
                st.markdown("#### Prediction")
                predicted = result_clf["predicted_system"]
                confidence = result_clf["confidence"]

                st.markdown(f"""
                <div class="result-box">
                    <div class="result-value" style="font-size:2rem;">{predicted}</div>
                    <div class="result-label">Most probable crystal system</div>
                    <div class="result-meta">Confidence: {confidence:.1%}</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("#### Probability distribution")
                proba = result_clf["probabilities"]
                proba_sorted = dict(sorted(proba.items(), key=lambda x: -x[1]))

                fig_proba = go.Figure(go.Bar(
                    y=list(proba_sorted.keys()),
                    x=list(proba_sorted.values()),
                    orientation="h",
                    marker=dict(
                        color=list(proba_sorted.values()),
                        colorscale=[[0, "#1c2a3a"], [1, "#3b5bdb"]],
                    ),
                    text=[f"{v:.1%}" for v in proba_sorted.values()],
                    textposition="outside",
                    textfont=dict(color="#c9d1d9"),
                ))
                fig_proba.update_layout(
                    xaxis=dict(range=[0, 1], tickformat=".0%"),
                    height=300,
                    **PLOTLY_LAYOUT,
                )
                st.plotly_chart(fig_proba, use_container_width=True)

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown("#### Feature importance for crystal system classification")
    feat_imp_path = os.path.join(MODELS_DIR, "crystal_clf_feature_importance.csv")
    if os.path.exists(feat_imp_path):
        feat_imp_df = pd.read_csv(feat_imp_path)
        fig_imp = go.Figure(go.Bar(
            y=feat_imp_df["Feature"].tolist()[::-1],
            x=feat_imp_df["Importance"].tolist()[::-1],
            orientation="h",
            marker=dict(
                color=feat_imp_df["Importance"].tolist()[::-1],
                colorscale=[[0, "#1c2030"], [1, "#3b5bdb"]],
            ),
        ))
        fig_imp.update_layout(
            title="Which composition features best distinguish crystal systems",
            xaxis_title="Gini importance",
            height=420,
            **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("#### Crystal system reference")
    cs_info = {
        "Triclinic": "Lowest symmetry. No rotation axes other than identity. Example: Kyanite, Plagioclase feldspar.",
        "Monoclinic": "One 2-fold rotation axis. Most common system among minerals. Example: Gypsum, Orthoclase.",
        "Orthorhombic": "Three mutually perpendicular 2-fold axes. Example: Olivine, Aragonite.",
        "Tetragonal": "One 4-fold axis. Example: Zircon, Rutile.",
        "Trigonal": "One 3-fold axis. Often grouped with Hexagonal. Example: Quartz, Calcite, Corundum.",
        "Hexagonal": "One 6-fold axis. Example: Apatite, Beryl.",
        "Cubic": "Highest symmetry. Four 3-fold axes. Example: Diamond, Garnet, Halite, Pyrite.",
    }
    for system, desc in cs_info.items():
        st.markdown(f'<div class="info-card"><b>{system}</b> — {desc}</div>', unsafe_allow_html=True)


elif mode == "Inverse Design":
    st.markdown('<p class="page-title">Inverse Material Design</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Evolutionary search for descriptor combinations that satisfy a target hardness.</p>', unsafe_allow_html=True)
    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)

    if not DEAP_AVAILABLE:
        st.error("DEAP is not installed. Run: pip install deap")
        st.stop()

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("#### Target")
        target = st.slider("Target Mohs hardness", min_value=1.0, max_value=10.0, value=6.0, step=0.5)
        st.info(f"Reference mineral: **{hardness_to_mineral(target)}**")

        st.markdown("#### Locked constraints")
        locked = {}
        lock_cols = st.columns(2)
        for i, fname in enumerate(FEATURE_NAMES):
            col_idx = i % 2
            with lock_cols[col_idx]:
                bounds = mdl["feature_bounds"].get(fname, (0.0, 100.0))
                do_lock = st.checkbox(f"Lock {fname}", key=f"inv_lock_{fname}")
                if do_lock:
                    val = st.number_input(f"{fname}", min_value=float(bounds[0]), max_value=float(bounds[1]),
                                          value=float(mdl["feature_medians"].get(fname, bounds[0])), key=f"inv_lockval_{fname}")
                    locked[fname] = val

    with col2:
        st.markdown("#### Search parameters")
        ga_pop = st.slider("Population size", 50, 300, 100, step=50)
        ga_gen = st.slider("Generations", 20, 100, 50, step=10)
        ga_solutions = st.slider("Solutions to return", 3, 10, 5)

        if st.button("Run evolutionary search", use_container_width=True, type="primary"):
            with st.spinner("Searching..."):
                start = time.time()
                solutions = inverse_design(
                    target_hardness=target,
                    models=mdl["synth_models"],
                    scaler=mdl["synth_scaler"],
                    feature_bounds=mdl["feature_bounds"],
                    locked_features=locked if locked else None,
                    population_size=ga_pop,
                    generations=ga_gen,
                    n_solutions=ga_solutions,
                )
                elapsed = time.time() - start

            st.success(f"Search complete. {len(solutions)} solutions found in {elapsed:.1f}s.")
            for idx, sol in enumerate(solutions):
                with st.expander(f"Solution {idx + 1} — Predicted {sol['predicted_hardness']} Mohs (error: {sol['error']:.3f})", expanded=(idx == 0)):
                    cats = list(sol["features"].keys())
                    vals = list(sol["features"].values())
                    norm = [(v - mdl["feature_bounds"].get(f, (0, 1))[0]) / max(mdl["feature_bounds"].get(f, (0, 1))[1] - mdl["feature_bounds"].get(f, (0, 1))[0], 1e-6) for f, v in zip(cats, vals)]
                    fig_radar = go.Figure()
                    fig_radar.add_trace(go.Scatterpolar(r=norm + [norm[0]], theta=cats + [cats[0]], fill="toself", fillcolor="rgba(59, 91, 219, 0.12)", line=dict(color="#3b5bdb", width=2)))
                    fig_radar.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255,255,255,0.06)"), angularaxis=dict(gridcolor="rgba(255,255,255,0.06)")), showlegend=False, height=300, **PLOTLY_LAYOUT)
                    st.plotly_chart(fig_radar, use_container_width=True)
                    df_sol = pd.DataFrame([{"Descriptor": k, "Value": f"{v:.4f}", "Min": f"{mdl['feature_bounds'].get(k, (0,0))[0]:.4f}", "Max": f"{mdl['feature_bounds'].get(k, (0,0))[1]:.4f}"} for k, v in sol["features"].items()])
                    st.dataframe(df_sol, use_container_width=True, hide_index=True)


elif mode == "Sensitivity Analysis":
    st.markdown('<p class="page-title">Sensitivity Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Vary individual descriptors to observe their effect on predicted hardness.</p>', unsafe_allow_html=True)
    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)

    col_sliders, col_result = st.columns([3, 2])
    with col_sliders:
        st.markdown("#### Descriptor values")
        sim_features = {}
        slider_cols = st.columns(2)
        for i, fname in enumerate(FEATURE_NAMES):
            col_idx = i % 2
            with slider_cols[col_idx]:
                bounds = mdl["feature_bounds"].get(fname, (0.0, 100.0))
                default = mdl["feature_medians"].get(fname, (bounds[0] + bounds[1]) / 2)
                sim_features[fname] = st.slider(fname, min_value=float(bounds[0]), max_value=float(bounds[1]), value=float(default), step=float((bounds[1] - bounds[0]) / 200), help=FEATURE_DESCRIPTIONS.get(fname, ""), key=f"sim_{fname}")

    with col_result:
        sim_result = simulate(sim_features, mdl["synth_models"], mdl["synth_scaler"])
        st.markdown("#### Current prediction")
        st.plotly_chart(create_gauge(sim_result["prediction"], "Ensemble prediction"), use_container_width=True)
        st.markdown(f'<div class="result-box"><div class="result-value">{sim_result["prediction"]}</div><div class="result-label">{hardness_to_mineral(sim_result["prediction"])}</div><div class="result-meta">ensemble std: {sim_result["uncertainty"]:.3f}</div></div>', unsafe_allow_html=True)
        st.markdown("#### Per-model predictions")
        for mname, mpred in sim_result["individual"].items():
            st.progress(mpred / 10.0, text=f"{mname}: {mpred} Mohs")

    st.markdown('<div class="rule"></div>', unsafe_allow_html=True)
    st.markdown("#### Single-descriptor sweep")
    trend_feature = st.selectbox("Descriptor to sweep", FEATURE_NAMES, index=0, format_func=lambda x: f"{x} — {FEATURE_DESCRIPTIONS.get(x, '')}")
    trend_data = generate_trend_data(base_features=sim_features, vary_feature=trend_feature, models=mdl["synth_models"], scaler=mdl["synth_scaler"], feature_bounds=mdl["feature_bounds"])

    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(x=np.concatenate([trend_data["x"], trend_data["x"][::-1]]), y=np.concatenate([trend_data["y_mean"] + trend_data["y_std"], (trend_data["y_mean"] - trend_data["y_std"])[::-1]]), fill="toself", fillcolor="rgba(59, 91, 219, 0.08)", line=dict(color="rgba(0,0,0,0)"), name="Uncertainty band", hoverinfo="skip"))
    colors = {"Linear Regression": "#fa5252", "Random Forest": "#3b5bdb", "XGBoost": "#2f9e44"}
    for mname, y_vals in trend_data["y_individual"].items():
        fig_trend.add_trace(go.Scatter(x=trend_data["x"], y=y_vals, mode="lines", name=mname, line=dict(color=colors.get(mname, "#6e7f96"), width=1.5, dash="dot"), opacity=0.55))
    fig_trend.add_trace(go.Scatter(x=trend_data["x"], y=trend_data["y_mean"], mode="lines", name="Ensemble mean", line=dict(color="#74c0fc", width=2.5)))
    fig_trend.add_trace(go.Scatter(x=[sim_features[trend_feature]], y=[sim_result["prediction"]], mode="markers", name="Current value", marker=dict(color="#fa5252", size=12, symbol="diamond", line=dict(color="white", width=1.5))))
    fig_trend.update_layout(title=f"Effect of {trend_feature} on predicted hardness", xaxis_title=trend_feature, yaxis_title="Predicted Hardness (Mohs)", yaxis=dict(range=[0, 10]), height=430, legend=dict(orientation="h", yanchor="bottom", y=1.02), **PLOTLY_LAYOUT)
    st.plotly_chart(fig_trend, use_container_width=True)


elif mode == "Feature Explainability":
    st.markdown('<p class="page-title">Feature Explainability</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Feature importances and local SHAP contributions for individual predictions.</p>', unsafe_allow_html=True)
    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)

    explain_model_name = st.selectbox("Model", list(mdl["synth_models"].keys()), index=list(mdl["synth_models"].keys()).index(mdl["synth_best"]) if mdl["synth_best"] in mdl["synth_models"] else 0)
    model_to_explain = mdl["synth_models"][explain_model_name]

    tab_imp, tab_shap, tab_insights = st.tabs(["Feature Importance", "SHAP", "Observations"])

    with tab_imp:
        importance = get_feature_importance(model_to_explain, explain_model_name)
        features_sorted = list(importance.keys())
        values_sorted = list(importance.values())
        fig_imp = go.Figure()
        fig_imp.add_trace(go.Bar(y=features_sorted[::-1], x=values_sorted[::-1], orientation="h", marker=dict(color=values_sorted[::-1], colorscale=[[0, "#1c2030"], [0.5, "#3b5bdb"], [1, "#2f9e44"]], line=dict(width=0)), text=[f"{v:.1f}%" for v in values_sorted[::-1]], textposition="outside", textfont=dict(size=11, color="#c9d1d9")))
        fig_imp.update_layout(title=f"Feature contributions — {explain_model_name}", xaxis_title="Importance (%)", height=520, **PLOTLY_LAYOUT)
        st.plotly_chart(fig_imp, use_container_width=True)

    with tab_shap:
        explain_features = {}
        exp_cols = st.columns(3)
        for i, fname in enumerate(FEATURE_NAMES):
            with exp_cols[i % 3]:
                bounds = mdl["feature_bounds"].get(fname, (0.0, 100.0))
                default = mdl["feature_medians"].get(fname, 0.0)
                explain_features[fname] = st.number_input(fname, min_value=float(bounds[0]), max_value=float(bounds[1]), value=float(default), key=f"shap_inp_{fname}")

        if st.button("Compute SHAP contributions", use_container_width=True, type="primary"):
            with st.spinner("Computing SHAP values..."):
                local_shap = compute_local_shap(model=model_to_explain, scaler=mdl["synth_scaler"], feature_values=explain_features, X_background=mdl["X_bg"], model_name=explain_model_name)
            shap_sorted = dict(sorted(local_shap.items(), key=lambda x: abs(x[1]), reverse=True))
            features_s = list(shap_sorted.keys())
            values_s = list(shap_sorted.values())
            colors_s = ["#2f9e44" if v > 0 else "#fa5252" for v in values_s]
            fig_shap = go.Figure()
            fig_shap.add_trace(go.Bar(y=features_s[::-1], x=values_s[::-1], orientation="h", marker_color=colors_s[::-1], text=[f"{v:+.3f}" for v in values_s[::-1]], textposition="outside", textfont=dict(color="#c9d1d9")))
            fig_shap.update_layout(title="SHAP contributions (local explanation)", xaxis_title="SHAP value", height=520, **PLOTLY_LAYOUT)
            st.plotly_chart(fig_shap, use_container_width=True)

    with tab_insights:
        importance = get_feature_importance(model_to_explain, explain_model_name)
        insights = generate_insights(importance)
        for insight in insights:
            st.markdown(f'<div class="info-card">{insight}</div>', unsafe_allow_html=True)


elif mode == "Minerals Database":
    st.markdown('<p class="page-title">Minerals Database</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Search and inspect predicted versus experimental hardness for minerals in the reference dataset.</p>', unsafe_allow_html=True)
    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)

    if minerals_pred_df is None or len(minerals_pred_df) == 0:
        st.info("Processed minerals file not found at data/processed_minerals.csv.")
        st.stop()

    c_s1, c_s2 = st.columns([2, 1])
    with c_s1:
        search_query = st.text_input("Search by name", value="", placeholder="Quartz, Diamond, Calcite...")
    with c_s2:
        crystal_filter = st.selectbox("Crystal structure", ["All"] + sorted(list(minerals_pred_df["Crystal Structure"].dropna().unique())))

    filtered_df = minerals_pred_df.copy()
    if search_query:
        filtered_df = filtered_df[filtered_df["Name"].str.contains(search_query, case=False, na=False)]
    if crystal_filter != "All":
        filtered_df = filtered_df[filtered_df["Crystal Structure"] == crystal_filter]

    st.caption(f"{len(filtered_df)} records shown of {len(minerals_pred_df)} total.")
    st.dataframe(filtered_df[["Name", "Crystal Structure", "Mohs Hardness", "Predicted Hardness", "density_Total"]], use_container_width=True, hide_index=True)

    st.markdown("#### Mineral inspector")
    selected_mineral = st.selectbox("Select mineral", options=filtered_df["Name"].tolist(), index=0 if len(filtered_df) > 0 else None)

    if selected_mineral:
        min_row = filtered_df[filtered_df["Name"] == selected_mineral].iloc[0]
        min_df_row = pd.DataFrame([min_row[FEATURE_NAMES].to_dict()])
        st_mu, st_sigma = mdl["stochastic"].predict_batch(min_df_row)
        st_mu = st_mu[0]
        st_sigma = st_sigma[0]

        c_i1, c_i2 = st.columns([1, 1])
        with c_i1:
            st.markdown(f"**{selected_mineral}**")
            st.markdown(f"Crystal system: `{min_row['Crystal Structure']}`")
            st.markdown(f"Experimental hardness: `{min_row['Mohs Hardness']} Mohs`")
            st.markdown(f"Ensemble prediction: `{min_row['Predicted Hardness']} Mohs`")
            st.markdown(f"Probabilistic prediction: `{st_mu:.2f} Mohs` (sigma: `{st_sigma:.3f}`)")
            st.markdown(f"Compound density: `{min_row['density_Total']} g/cm3`")

            fig_compare = go.Figure()
            fig_compare.add_trace(go.Bar(x=["Experimental", "Ensemble", "Probabilistic"], y=[min_row["Mohs Hardness"], min_row["Predicted Hardness"], st_mu], marker_color=["#3b5bdb", "#4dabf7", "#2f9e44"], text=[f"{v:.2f}" for v in [min_row["Mohs Hardness"], min_row["Predicted Hardness"], st_mu]], textposition="auto"))
            fig_compare.update_layout(title=f"Hardness comparison — {selected_mineral}", yaxis_title="Mohs Hardness", yaxis=dict(range=[0, 10.5]), height=280, **PLOTLY_LAYOUT)
            st.plotly_chart(fig_compare, use_container_width=True)

        with c_i2:
            st.markdown("#### Descriptors")
            df_min_feat = pd.DataFrame([{"Descriptor": k, "Value": f"{float(min_row[k]):.4f}", "Description": FEATURE_DESCRIPTIONS.get(k, "")} for k in FEATURE_NAMES])
            st.dataframe(df_min_feat, use_container_width=True, hide_index=True)


elif mode == "Model Performance":
    st.markdown('<p class="page-title">Model Performance</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Comparing synthetic-trained vs real-mineral-trained models. Quantifying the generalization gap and domain shift.</p>', unsafe_allow_html=True)
    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)

    from sklearn.metrics import mean_squared_error, r2_score

    tab_real, tab_synth, tab_compare, tab_gap = st.tabs([
        "Real Mineral Model",
        "Synthetic Model Validation",
        "Dataset Comparison",
        "Why Synthetic Data Fails",
    ])

    with tab_real:
        st.markdown("#### 5-fold cross-validation — real mineral training")
        st.markdown('<div class="callout-real">These metrics come from training on 637 experimental Mohs hardness values. Because the dataset is small, 5-fold cross-validation is used as the primary evaluation protocol, which gives a more honest estimate than a single train/test split.</div>', unsafe_allow_html=True)

        if mdl["real_available"] and mdl["real_cv_metrics"]:
            rows = []
            for mname, m in mdl["real_cv_metrics"].items():
                rows.append({"Model": mname, "CV R2": f"{m['cv_r2']:.4f}", "CV RMSE": f"{m['cv_rmse']:.4f}", "CV MAE": f"{m['cv_mae']:.4f}"})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            oof_path = os.path.join(MODELS_DIR, "real_oof_predictions.csv")
            if os.path.exists(oof_path):
                oof_df = pd.read_csv(oof_path)
                st.markdown("#### OOF predictions vs experimental hardness")
                fig_oof = go.Figure()
                fig_oof.add_trace(go.Scatter(x=oof_df["Mohs_Hardness"], y=oof_df["OOF_Ensemble"], mode="markers", name="OOF Predictions", marker=dict(color="#2f9e44", size=6, opacity=0.7)))
                fig_oof.add_shape(type="line", line=dict(dash="dash", color="#3d4556", width=1.5), x0=0, y0=0, x1=10, y1=10)
                fig_oof.update_layout(title="Real mineral model: OOF predicted vs experimental Mohs hardness", xaxis_title="Experimental Mohs Hardness", yaxis_title="OOF Predicted Hardness", height=420, **PLOTLY_LAYOUT)
                st.plotly_chart(fig_oof, use_container_width=True)

                residuals = oof_df["OOF_Ensemble"] - oof_df["Mohs_Hardness"]
                fig_resid = go.Figure()
                fig_resid.add_trace(go.Histogram(x=residuals, nbinsx=40, marker_color="#3b5bdb", opacity=0.8, name="Residuals"))
                fig_resid.add_vline(x=0, line_dash="dash", line_color="#6e7f96")
                fig_resid.update_layout(title="Residual distribution (OOF)", xaxis_title="Predicted - Actual (Mohs)", yaxis_title="Count", height=280, **PLOTLY_LAYOUT)
                st.plotly_chart(fig_resid, use_container_width=True)
        else:
            st.info("Real mineral models not yet trained. Run: python models/train_real.py")

    with tab_synth:
        st.markdown("#### Synthetic-trained models on real minerals")
        st.markdown('<div class="callout-warn">The models below were trained on 10,407 GAN-generated samples and evaluated on the 637 experimental minerals. The drop in R2 compared to the synthetic test set quantifies the domain shift.</div>', unsafe_allow_html=True)

        if minerals_pred_df is not None:
            y_true = minerals_pred_df["Mohs Hardness"].values
            y_pred = minerals_pred_df["Predicted Hardness"].values
            real_rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            real_r2 = float(r2_score(y_true, y_pred))

            st_mu, _ = mdl["stochastic"].predict_batch(minerals_pred_df)
            stochastic_rmse = float(np.sqrt(mean_squared_error(y_true, st_mu)))
            stochastic_r2 = float(r2_score(y_true, st_mu))

            c_m1, c_m2, c_m3 = st.columns(3)
            c_m1.metric("Ensemble R2 (on real)", f"{real_r2:.3f}", help="vs. R2>0.42 on synthetic test set")
            c_m2.metric("Stochastic R2 (on real)", f"{stochastic_r2:.3f}")
            c_m3.metric("Minerals tested", f"{len(minerals_pred_df)}")

            df_synth_compare = pd.DataFrame([
                {"Method": "Deterministic Ensemble (synth-trained)", "R2": f"{real_r2:.4f}", "RMSE": f"{real_rmse:.4f}"},
                {"Method": "Probabilistic Boosting (synth-trained)", "R2": f"{stochastic_r2:.4f}", "RMSE": f"{stochastic_rmse:.4f}"},
            ])
            if mdl["real_available"] and mdl["real_cv_metrics"]:
                ens_cv = mdl["real_cv_metrics"].get("Ensemble", {})
                df_synth_compare = pd.concat([df_synth_compare, pd.DataFrame([{
                    "Method": "Real Mineral Ensemble (CV, real-trained)",
                    "R2": f"{ens_cv.get('cv_r2', 'N/A')}",
                    "RMSE": f"{ens_cv.get('cv_rmse', 'N/A')}",
                }])], ignore_index=True)

            st.dataframe(df_synth_compare, use_container_width=True, hide_index=True)

            col_g1, col_g2 = st.columns(2)
            with col_g1:
                df_plot = minerals_pred_df.copy()
                df_plot["Stochastic"] = st_mu
                fig_scatter = px.scatter(df_plot, x="Mohs Hardness", y="Stochastic", hover_name="Name", color="Crystal Structure", opacity=0.65, labels={"Mohs Hardness": "Experimental", "Stochastic": "Probabilistic model"})
                fig_scatter.add_shape(type="line", line=dict(dash="dash", color="#3d4556", width=1.5), x0=0, y0=0, x1=10, y1=10)
                fig_scatter.update_layout(height=430, **PLOTLY_LAYOUT)
                st.plotly_chart(fig_scatter, use_container_width=True)

            with col_g2:
                from data.data_pipeline import load_training_data, clean_data
                try:
                    df_train_raw = clean_data(load_training_data())
                    fig_hist = go.Figure()
                    fig_hist.add_trace(go.Histogram(x=df_train_raw[TARGET], name="Synthetic (10,407)", marker_color="#1e3a5f", opacity=0.65, nbinsx=30))
                    fig_hist.add_trace(go.Histogram(x=minerals_pred_df["Mohs Hardness"], name="Real minerals (637)", marker_color="#2f9e44", opacity=0.65, nbinsx=30))
                    fig_hist.update_layout(barmode="overlay", height=430, xaxis_title="Hardness (Mohs)", yaxis_title="Count", **PLOTLY_LAYOUT)
                    st.plotly_chart(fig_hist, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not load training distribution: {e}")

    with tab_compare:
        st.markdown("#### Synthetic vs real mineral feature distributions")
        st.markdown('<div class="callout-warn">If the synthetic dataset faithfully represented real minerals, these distributions should overlap closely. Significant divergence reveals the GAN did not fully learn the underlying physical distribution.</div>', unsafe_allow_html=True)

        try:
            from data.data_pipeline import load_training_data, clean_data
            df_synth = clean_data(load_training_data())
            df_real_full = build_real_feature_matrix()

            feature_to_plot = st.selectbox("Select descriptor", FEATURE_NAMES)

            fig_comp = go.Figure()
            synth_col = df_synth[feature_to_plot].dropna()
            real_col_name = {
                "allelectrons_Total": "allelectrons_Total",
                "allelectrons_Average": "allelectrons_Average",
                "atomicweight_Average": "atomicweight_Average",
                "ionenergy_Average": "ionenergy_Average",
                "el_neg_chi_Average": "el_neg_chi_Average",
                "R_vdw_element_Average": "R_vdw_Average",
                "R_cov_element_Average": "R_cov_Average",
                "zaratio_Average": "zaratio_Average",
                "density_Average": "density_elem_Average",
                "density_Total": "Specific_Gravity",
                "val_e_Average": "valence_Average",
            }.get(feature_to_plot)

            fig_comp.add_trace(go.Histogram(x=synth_col, name="Synthetic (GAN)", marker_color="#5c3d8f", opacity=0.7, nbinsx=40, histnorm="probability density"))
            if real_col_name and real_col_name in df_real_full.columns:
                real_col = df_real_full[real_col_name].dropna()
                fig_comp.add_trace(go.Histogram(x=real_col, name="Real minerals", marker_color="#2f9e44", opacity=0.7, nbinsx=40, histnorm="probability density"))
            fig_comp.update_layout(barmode="overlay", title=f"Distribution: {feature_to_plot}", xaxis_title="Value", yaxis_title="Probability density", height=380, **PLOTLY_LAYOUT)
            st.plotly_chart(fig_comp, use_container_width=True)

            st.markdown("#### Correlation with hardness: synthetic vs real")
            synth_corrs = df_synth[FEATURE_NAMES + [TARGET]].corr()[TARGET].drop(TARGET)
            real_corr_map = {"allelectrons_Total": "allelectrons_Total", "allelectrons_Average": "allelectrons_Average", "atomicweight_Average": "atomicweight_Average", "ionenergy_Average": "ionenergy_Average", "el_neg_chi_Average": "el_neg_chi_Average", "density_Average": "density_elem_Average"}
            real_corrs = {}
            for fname, rname in real_corr_map.items():
                if rname in df_real_full.columns:
                    real_corrs[fname] = df_real_full[[rname, "Mohs_Hardness"]].corr().iloc[0, 1]

            corr_df = pd.DataFrame({
                "Feature": list(synth_corrs.index),
                "Correlation (Synthetic)": [round(synth_corrs[f], 3) for f in synth_corrs.index],
                "Correlation (Real)": [round(real_corrs.get(f, float("nan")), 3) for f in synth_corrs.index],
            })
            fig_corr = go.Figure()
            fig_corr.add_trace(go.Bar(name="Synthetic", x=corr_df["Feature"], y=corr_df["Correlation (Synthetic)"], marker_color="#5c3d8f"))
            fig_corr.add_trace(go.Bar(name="Real", x=corr_df["Feature"], y=corr_df["Correlation (Real)"], marker_color="#2f9e44"))
            fig_corr.update_layout(barmode="group", title="Feature-hardness correlation: synthetic vs real", yaxis_title="Pearson correlation", height=380, **PLOTLY_LAYOUT)
            st.plotly_chart(fig_corr, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not render comparison: {e}")

    with tab_gap:
        st.markdown("#### Limitations of the synthetic training dataset")
        st.markdown("""
        The training dataset (`train.csv`, 10,407 rows) is the **Kaggle Playground Series S3E25 dataset**,
        synthetically generated by a deep learning model trained on a small set of real mineral Mohs hardness
        values. This has the following documented consequences:
        """)

        issues = [
            ("Quantized hardness values",
             "The target variable takes only ~50 discrete values (1.0, 1.3, 1.5, 1.8, 2.0, ...). "
             "Real minerals span a continuum. This means the model effectively learns a classification task "
             "rather than a true regression."),
            ("Physically impossible samples",
             "76 rows have allelectrons_Total = 0, which is physically impossible — every real compound "
             "contains electrons. These samples introduce noise that does not correspond to any real material."),
            ("Weak feature-hardness correlations",
             "The strongest correlation in the synthetic data is 0.40 (atomicweight_Average vs Hardness). "
             "In the real minerals dataset, the correlation structure is different — crystal structure explains "
             "a substantial fraction of variance that the synthetic dataset cannot capture."),
            ("Missing crystal structure",
             "Crystal structure determines hardness more than composition. Diamond and graphite are both pure "
             "carbon (C), yet diamond has Mohs hardness 10 and graphite has 1.5. The synthetic dataset "
             "contains no structural information, placing a hard ceiling on model accuracy."),
            ("Distribution shift",
             "The synthetic data distribution does not match the real mineral distribution (shown in the "
             "Dataset Comparison tab). Features like allelectrons_Total and density_Total have different "
             "ranges and shapes. A model trained on synthetic data is implicitly learning the wrong prior."),
            ("Evaluation inflation",
             "Reporting R2 > 0.42 on a synthetic test set (drawn from the same GAN distribution as the "
             "training set) overstates real-world performance. The R2 on real minerals is substantially "
             "lower, which is the correct measure of generalization."),
        ]

        for title, desc in issues:
            st.markdown(f'<div class="info-card"><b>{title}</b><br><span style="color:#8b98a9;">{desc}</span></div>', unsafe_allow_html=True)

        st.markdown("""
        #### What the real mineral model adds

        Training on 637 experimental Mohs hardness values with crystal structure as a feature:

        - Crystal structure is encoded as an ordinal variable (1=Triclinic ... 7=Cubic), capturing the
          symmetry gradient from lowest to highest.
        - Specific gravity (a measured bulk density) is included as a direct physical observable.
        - Molar mass and molar volume constrain the atomic packing geometry.
        - 5-fold cross-validation is used instead of a single holdout split, giving a lower-variance
          estimate of generalization performance on the small dataset.

        The crystal structure classifier (3112 training samples, all minerals in the database) demonstrates
        that composition-to-structure prediction is tractable, and outperforms the majority-class baseline
        by a meaningful margin. This is a separate, complete ML task that stands independently as a
        research contribution.
        """)
