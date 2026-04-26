"""
AI-Assisted Material Design Platform — Streamlit Application
=============================================================
A decision-support system for predicting, designing, and exploring
materials based on Mohs hardness requirements.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
import sys
import time

# ─── Path setup ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.helpers import (
    FEATURE_NAMES, FEATURE_DESCRIPTIONS, TARGET, MOHS_REFERENCE,
    MODELS_DIR, hardness_to_mineral, ensure_dirs,
)
from data.data_pipeline import load_minerals_data
from models.trainer import load_trained_models, load_metrics, load_best_model_name
from models.predictor import predict, load_scaler, load_feature_bounds, load_feature_medians
from modules.whatif_simulator import simulate, generate_trend_data
from modules.explainability import get_feature_importance, generate_insights, compute_local_shap

try:
    from modules.inverse_design import inverse_design, DEAP_AVAILABLE
except ImportError:
    DEAP_AVAILABLE = False

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Material Design Platform",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Main title styling */
    .main-title {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin-bottom: 0;
    }

    .sub-title {
        color: #8b8fa3;
        font-size: 1rem;
        font-weight: 400;
        margin-top: -10px;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a1c2e 0%, #2d2f45 100%);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        transition: all 0.3s ease;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
    }
    .metric-card:hover {
        border-color: rgba(102, 126, 234, 0.7);
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(102, 126, 234, 0.2);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        color: #8b8fa3;
        font-size: 0.85rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }

    /* Result card */
    .result-card {
        background: linear-gradient(135deg, #0f3460 0%, #1a1a2e 100%);
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-radius: 20px;
        padding: 32px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .result-value {
        font-size: 4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #10b981, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .result-subtitle {
        color: #6ee7b7;
        font-size: 1.1rem;
        margin-top: 8px;
    }

    /* Insight box */
    .insight-box {
        background: rgba(102, 126, 234, 0.08);
        border-left: 4px solid #667eea;
        border-radius: 0 12px 12px 0;
        padding: 16px 20px;
        margin: 8px 0;
    }

    /* Mode selector pills */
    .mode-pill {
        display: inline-block;
        padding: 8px 20px;
        border-radius: 30px;
        font-weight: 600;
        font-size: 0.9rem;
        margin: 4px;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1c2e 100%);
    }

    /* Table styling */
    .styled-table {
        border-collapse: collapse;
        width: 100%;
        border-radius: 12px;
        overflow: hidden;
    }
    .styled-table th {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 12px 16px;
        text-align: left;
        font-weight: 600;
    }
    .styled-table td {
        padding: 10px 16px;
        border-bottom: 1px solid rgba(255,255,255,0.05);
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Divider */
    .gradient-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, #764ba2, transparent);
        margin: 20px 0;
        border: none;
    }
</style>
""", unsafe_allow_html=True)


# ─── Session state initialization ────────────────────────────────────────────
def init_session():
    if "models_trained" not in st.session_state:
        st.session_state.models_trained = False
    if "models" not in st.session_state:
        st.session_state.models = {}
    if "scaler" not in st.session_state:
        st.session_state.scaler = None
    if "feature_bounds" not in st.session_state:
        st.session_state.feature_bounds = {}
    if "feature_medians" not in st.session_state:
        st.session_state.feature_medians = {}
    if "metrics" not in st.session_state:
        st.session_state.metrics = {}
    if "best_model" not in st.session_state:
        st.session_state.best_model = ""
    if "X_train" not in st.session_state:
        st.session_state.X_train = None
    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None

init_session()


# ─── Model loading / training ────────────────────────────────────────────────
@st.cache_resource
def load_or_train():
    """Load existing models. Models must be pre-trained via train_models.py."""
    ensure_dirs()

    # Check if models already exist
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    rf_path = os.path.join(MODELS_DIR, "random_forest.pkl")

    if os.path.exists(scaler_path) and os.path.exists(rf_path):
        models = load_trained_models()
        metrics = load_metrics()
        best_name = load_best_model_name()
        scaler = load_scaler()
        feature_bounds = load_feature_bounds()
        feature_medians = load_feature_medians()

        # Build background data for SHAP (from saved CSV + engineering)
        from data.data_pipeline import load_training_data, clean_data, engineer_features, ALL_FEATURE_NAMES
        df = clean_data(load_training_data())
        df_eng = engineer_features(df[FEATURE_NAMES])
        X_bg = scaler.transform(df_eng[ALL_FEATURE_NAMES].values[:500])

        return models, metrics, best_name, scaler, feature_bounds, feature_medians, X_bg
    else:
        st.error("⚠️ No trained models found. Please run `python train_models.py` first.")
        st.stop()


# ─── Plotly theme helpers ────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#c4c7d4"),
    margin=dict(l=40, r=40, t=50, b=40),
)

GRADIENT_COLORS = ["#667eea", "#764ba2", "#f093fb", "#f5576c", "#4facfe"]
GREEN_GRADIENT = ["#10b981", "#34d399", "#6ee7b7", "#a7f3d0"]


def create_gauge(value, title="Predicted Hardness"):
    """Create a gauge chart for hardness prediction."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        number={"font": {"size": 48, "color": "#10b981"}, "suffix": " Mohs"},
        title={"text": title, "font": {"size": 16, "color": "#8b8fa3"}},
        gauge={
            "axis": {"range": [0, 10], "tickwidth": 2, "tickcolor": "#4a4d6a",
                     "tickvals": list(range(11)),
                     "ticktext": [str(i) for i in range(11)]},
            "bar": {"color": "rgba(16, 185, 129, 0.8)", "thickness": 0.3},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 2.5], "color": "rgba(239, 68, 68, 0.15)"},
                {"range": [2.5, 5], "color": "rgba(251, 191, 36, 0.15)"},
                {"range": [5, 7.5], "color": "rgba(59, 130, 246, 0.15)"},
                {"range": [7.5, 10], "color": "rgba(16, 185, 129, 0.15)"},
            ],
            "threshold": {
                "line": {"color": "#f5576c", "width": 3},
                "thickness": 0.8,
                "value": value,
            },
        },
    ))
    fig.update_layout(
        height=300,
        **PLOTLY_LAYOUT,
    )
    return fig


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="main-title">🔬 MatDesign AI</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">AI-Assisted Material Design</p>', unsafe_allow_html=True)
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    mode = st.radio(
        "**Select Mode**",
        ["🔮 Predict", "🎯 Design", "🔬 Simulate", "📊 Explain"],
        index=0,
        help="Choose the analysis mode",
    )

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # Load models
    with st.spinner("Loading models..."):
        try:
            result = load_or_train()
            models, metrics, best_model, scaler, feature_bounds, feature_medians, X_train = result
            st.session_state.models = models
            st.session_state.metrics = metrics
            st.session_state.best_model = best_model
            st.session_state.scaler = scaler
            st.session_state.feature_bounds = feature_bounds
            st.session_state.feature_medians = feature_medians
            st.session_state.X_train = X_train
            st.session_state.models_trained = True
        except Exception as e:
            st.error(f"Error loading models: {e}")
            st.stop()

    # Display model metrics in sidebar
    if st.session_state.models_trained:
        st.markdown("### 📈 Model Performance")
        for name, m in st.session_state.metrics.items():
            star = " ⭐" if name == st.session_state.best_model else ""
            with st.expander(f"{name}{star}", expanded=(name == st.session_state.best_model)):
                c1, c2 = st.columns(2)
                c1.metric("R²", f"{m['r2']:.4f}")
                c2.metric("RMSE", f"{m['rmse']:.4f}")

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 📚 Mohs Reference")
    for h, mineral in MOHS_REFERENCE.items():
        st.markdown(f"**{h}** — {mineral}")

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.caption("Built with Streamlit • scikit-learn • XGBoost • SHAP")


# ═══════════════════════════════════════════════════════════════════════════════
# MODE: PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
if mode == "🔮 Predict":
    st.markdown('<h1 class="main-title">🔮 Hardness Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Enter material features to predict Mohs hardness</p>', unsafe_allow_html=True)
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # Input form
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("### Input Features")
        feature_values = {}

        # Create 3 columns for inputs
        cols = st.columns(3)
        for i, fname in enumerate(FEATURE_NAMES):
            col_idx = i % 3
            with cols[col_idx]:
                bounds = st.session_state.feature_bounds.get(fname, (0.0, 1000.0))
                default = st.session_state.feature_medians.get(fname, (bounds[0] + bounds[1]) / 2)
                desc = FEATURE_DESCRIPTIONS.get(fname, fname)
                feature_values[fname] = st.number_input(
                    f"{fname}",
                    min_value=float(bounds[0]),
                    max_value=float(bounds[1]),
                    value=float(default),
                    step=float((bounds[1] - bounds[0]) / 100),
                    help=desc,
                    key=f"pred_{fname}",
                )

    with col_right:
        st.markdown("### 🎯 Prediction")

        if st.button("🚀 Predict Hardness", use_container_width=True, type="primary"):
            with st.spinner("Running ensemble prediction..."):
                result = predict(feature_values, st.session_state.models, st.session_state.scaler)
                st.session_state.last_prediction = result

        if st.session_state.last_prediction:
            result = st.session_state.last_prediction

            # Gauge chart
            st.plotly_chart(create_gauge(result["prediction"]), use_container_width=True)

            # Result card
            st.markdown(f"""
            <div class="result-card">
                <div class="result-value">{result['prediction']}</div>
                <div class="result-subtitle">
                    {hardness_to_mineral(result['prediction'])}
                </div>
                <div style="color: #8b8fa3; margin-top: 12px;">
                    Uncertainty: ±{result['uncertainty']:.3f} |
                    CI: [{result['confidence_interval'][0]}, {result['confidence_interval'][1]}]
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Individual model predictions
            st.markdown("#### Model Breakdown")
            for mname, mpred in result["individual"].items():
                star = " ⭐" if mname == st.session_state.best_model else ""
                col_a, col_b = st.columns([3, 1])
                col_a.markdown(f"**{mname}**{star}")
                col_b.markdown(f"`{mpred}`")


# ═══════════════════════════════════════════════════════════════════════════════
# MODE: DESIGN
# ═══════════════════════════════════════════════════════════════════════════════
elif mode == "🎯 Design":
    st.markdown('<h1 class="main-title">🎯 Inverse Material Design</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Generate material configurations for a target hardness</p>', unsafe_allow_html=True)
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    if not DEAP_AVAILABLE:
        st.error("⚠️ DEAP library not installed. Run: `pip install deap`")
        st.stop()

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### Target & Constraints")
        target = st.slider(
            "🎯 Target Hardness (Mohs)",
            min_value=1.0,
            max_value=10.0,
            value=6.0,
            step=0.5,
            help="Desired Mohs hardness value",
        )
        st.markdown(f"**Reference:** {hardness_to_mineral(target)}")

        st.markdown("### 🔒 Lock Features (Optional)")
        st.caption("Lock features to constrain the design space")
        locked = {}
        lock_cols = st.columns(2)
        for i, fname in enumerate(FEATURE_NAMES):
            col_idx = i % 2
            with lock_cols[col_idx]:
                bounds = st.session_state.feature_bounds.get(fname, (0.0, 100.0))
                do_lock = st.checkbox(f"Lock {fname}", key=f"lock_{fname}")
                if do_lock:
                    val = st.number_input(
                        f"  Value for {fname}",
                        min_value=float(bounds[0]),
                        max_value=float(bounds[1]),
                        value=float(st.session_state.feature_medians.get(fname, bounds[0])),
                        key=f"lockval_{fname}",
                    )
                    locked[fname] = val

    with col2:
        st.markdown("### ⚙️ GA Settings")
        ga_pop = st.slider("Population Size", 50, 300, 100, step=50)
        ga_gen = st.slider("Generations", 20, 100, 50, step=10)
        ga_solutions = st.slider("Solutions to Return", 3, 10, 5)

        if st.button("🧬 Run Inverse Design", use_container_width=True, type="primary"):
            with st.spinner("Running Genetic Algorithm..."):
                start = time.time()
                solutions = inverse_design(
                    target_hardness=target,
                    models=st.session_state.models,
                    scaler=st.session_state.scaler,
                    feature_bounds=st.session_state.feature_bounds,
                    locked_features=locked if locked else None,
                    population_size=ga_pop,
                    generations=ga_gen,
                    n_solutions=ga_solutions,
                )
                elapsed = time.time() - start

            st.success(f"✅ Found {len(solutions)} solutions in {elapsed:.2f}s")

            # Display solutions
            for idx, sol in enumerate(solutions):
                with st.expander(
                    f"🏅 Solution #{idx+1} — Predicted: {sol['predicted_hardness']} Mohs (error: {sol['error']:.3f})",
                    expanded=(idx == 0),
                ):
                    # Radar chart
                    categories = list(sol["features"].keys())
                    values = list(sol["features"].values())
                    # Normalize for radar (0-1 range)
                    normalized = []
                    for fname, val in zip(categories, values):
                        b = st.session_state.feature_bounds.get(fname, (0, 1))
                        rng = b[1] - b[0]
                        normalized.append((val - b[0]) / rng if rng > 0 else 0)

                    fig_radar = go.Figure()
                    fig_radar.add_trace(go.Scatterpolar(
                        r=normalized + [normalized[0]],
                        theta=categories + [categories[0]],
                        fill="toself",
                        fillcolor="rgba(102, 126, 234, 0.2)",
                        line=dict(color="#667eea", width=2),
                        name=f"Solution #{idx+1}",
                    ))
                    fig_radar.update_layout(
                        polar=dict(
                            bgcolor="rgba(0,0,0,0)",
                            radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255,255,255,0.1)"),
                            angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                        ),
                        showlegend=False,
                        height=350,
                        **PLOTLY_LAYOUT,
                    )
                    st.plotly_chart(fig_radar, use_container_width=True)

                    # Feature table
                    df_sol = pd.DataFrame([
                        {"Feature": k, "Value": f"{v:.4f}",
                         "Min": f"{st.session_state.feature_bounds.get(k, (0,0))[0]:.4f}",
                         "Max": f"{st.session_state.feature_bounds.get(k, (0,0))[1]:.4f}"}
                        for k, v in sol["features"].items()
                    ])
                    st.dataframe(df_sol, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MODE: SIMULATE
# ═══════════════════════════════════════════════════════════════════════════════
elif mode == "🔬 Simulate":
    st.markdown('<h1 class="main-title">🔬 What-If Simulator</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Interactively explore how features affect hardness</p>', unsafe_allow_html=True)
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    col_sliders, col_result = st.columns([3, 2])

    with col_sliders:
        st.markdown("### 🎛️ Adjust Features")
        feature_values = {}
        slider_cols = st.columns(2)
        for i, fname in enumerate(FEATURE_NAMES):
            col_idx = i % 2
            with slider_cols[col_idx]:
                bounds = st.session_state.feature_bounds.get(fname, (0.0, 100.0))
                default = st.session_state.feature_medians.get(fname, (bounds[0] + bounds[1]) / 2)
                feature_values[fname] = st.slider(
                    fname,
                    min_value=float(bounds[0]),
                    max_value=float(bounds[1]),
                    value=float(default),
                    step=float((bounds[1] - bounds[0]) / 200),
                    help=FEATURE_DESCRIPTIONS.get(fname, ""),
                    key=f"sim_{fname}",
                )

    with col_result:
        # Real-time prediction
        sim_result = simulate(feature_values, st.session_state.models, st.session_state.scaler)

        st.markdown("### 🎯 Live Prediction")
        st.plotly_chart(create_gauge(sim_result["prediction"], "Live Hardness"), use_container_width=True)

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{sim_result['prediction']}</div>
            <div class="metric-label">Predicted Hardness (Mohs)</div>
            <div style="color: #6ee7b7; margin-top: 8px;">
                {hardness_to_mineral(sim_result['prediction'])} · ±{sim_result['uncertainty']:.3f}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Model breakdown
        st.markdown("#### Individual Models")
        for mname, mpred in sim_result["individual"].items():
            st.progress(mpred / 10.0, text=f"{mname}: {mpred}")

    # Trend analysis
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 📈 Feature Trend Analysis")
    st.caption("Select a feature to see how it affects hardness (all others held constant)")

    trend_feature = st.selectbox(
        "Feature to vary",
        FEATURE_NAMES,
        index=0,
        format_func=lambda x: f"{x} — {FEATURE_DESCRIPTIONS.get(x, '')}",
    )

    trend_data = generate_trend_data(
        base_features=feature_values,
        vary_feature=trend_feature,
        models=st.session_state.models,
        scaler=st.session_state.scaler,
        feature_bounds=st.session_state.feature_bounds,
    )

    fig_trend = go.Figure()

    # Confidence band
    fig_trend.add_trace(go.Scatter(
        x=np.concatenate([trend_data["x"], trend_data["x"][::-1]]),
        y=np.concatenate([
            trend_data["y_mean"] + trend_data["y_std"],
            (trend_data["y_mean"] - trend_data["y_std"])[::-1],
        ]),
        fill="toself",
        fillcolor="rgba(102, 126, 234, 0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Uncertainty Band",
        hoverinfo="skip",
    ))

    # Individual model lines
    colors = {"Linear Regression": "#f5576c", "Random Forest": "#4facfe", "XGBoost": "#ffa726"}
    for mname, y_vals in trend_data["y_individual"].items():
        fig_trend.add_trace(go.Scatter(
            x=trend_data["x"],
            y=y_vals,
            mode="lines",
            name=mname,
            line=dict(color=colors.get(mname, "#ffffff"), width=1.5, dash="dot"),
            opacity=0.6,
        ))

    # Ensemble mean
    fig_trend.add_trace(go.Scatter(
        x=trend_data["x"],
        y=trend_data["y_mean"],
        mode="lines",
        name="Ensemble Mean",
        line=dict(color="#10b981", width=3),
    ))

    # Current value marker
    current_val = feature_values[trend_feature]
    current_pred = sim_result["prediction"]
    fig_trend.add_trace(go.Scatter(
        x=[current_val],
        y=[current_pred],
        mode="markers",
        name="Current Value",
        marker=dict(color="#f5576c", size=14, symbol="diamond",
                    line=dict(color="white", width=2)),
    ))

    fig_trend.update_layout(
        title=f"Effect of {trend_feature} on Hardness",
        xaxis_title=trend_feature,
        yaxis_title="Predicted Hardness (Mohs)",
        yaxis=dict(range=[0, 10]),
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        **PLOTLY_LAYOUT,
    )
    st.plotly_chart(fig_trend, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MODE: EXPLAIN
# ═══════════════════════════════════════════════════════════════════════════════
elif mode == "📊 Explain":
    st.markdown('<h1 class="main-title">📊 Model Explainability</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Understand what drives hardness predictions</p>', unsafe_allow_html=True)
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # Select model to explain
    explain_model_name = st.selectbox(
        "Model to explain",
        [n for n in st.session_state.models.keys()],
        index=list(st.session_state.models.keys()).index(st.session_state.best_model)
            if st.session_state.best_model in st.session_state.models else 0,
    )
    model_to_explain = st.session_state.models[explain_model_name]

    tab1, tab2, tab3 = st.tabs(["🏆 Feature Importance", "🌊 SHAP Analysis", "📝 Insights"])

    # ── Tab 1: Feature Importance ──
    with tab1:
        st.markdown("### Feature Importance Ranking")

        importance = get_feature_importance(model_to_explain, explain_model_name)

        features_sorted = list(importance.keys())
        values_sorted = list(importance.values())

        fig_imp = go.Figure()
        fig_imp.add_trace(go.Bar(
            y=features_sorted[::-1],
            x=values_sorted[::-1],
            orientation="h",
            marker=dict(
                color=values_sorted[::-1],
                colorscale=[[0, "#764ba2"], [0.5, "#667eea"], [1, "#10b981"]],
                line=dict(width=0),
            ),
            text=[f"{v:.1f}%" for v in values_sorted[::-1]],
            textposition="outside",
            textfont=dict(size=12, color="#c4c7d4"),
        ))
        fig_imp.update_layout(
            title=f"Feature Importance — {explain_model_name}",
            xaxis_title="Importance (%)",
            height=500,
            **PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    # ── Tab 2: SHAP Analysis ──
    with tab2:
        st.markdown("### SHAP Value Analysis")

        if explain_model_name == "Linear Regression":
            st.info("💡 For Linear Regression, SHAP values are derived from coefficients.")

        # Local SHAP for a specific prediction
        st.markdown("#### Local Explanation (Current Feature Values)")
        st.caption("See which features push the prediction up or down")

        # Use median values as defaults
        explain_features = {}
        exp_cols = st.columns(3)
        for i, fname in enumerate(FEATURE_NAMES):
            with exp_cols[i % 3]:
                bounds = st.session_state.feature_bounds.get(fname, (0.0, 100.0))
                default = st.session_state.feature_medians.get(fname, 0.0)
                explain_features[fname] = st.number_input(
                    fname,
                    min_value=float(bounds[0]),
                    max_value=float(bounds[1]),
                    value=float(default),
                    key=f"shap_{fname}",
                )

        if st.button("🔍 Compute SHAP Values", use_container_width=True, type="primary"):
            with st.spinner("Computing SHAP values..."):
                local_shap = compute_local_shap(
                    model=model_to_explain,
                    scaler=st.session_state.scaler,
                    feature_values=explain_features,
                    X_background=st.session_state.X_train,
                    model_name=explain_model_name,
                )

            # Waterfall-style bar chart
            shap_sorted = dict(sorted(local_shap.items(), key=lambda x: abs(x[1]), reverse=True))
            features_s = list(shap_sorted.keys())
            values_s = list(shap_sorted.values())
            colors_s = ["#10b981" if v > 0 else "#f5576c" for v in values_s]

            fig_shap = go.Figure()
            fig_shap.add_trace(go.Bar(
                y=features_s[::-1],
                x=values_s[::-1],
                orientation="h",
                marker_color=colors_s[::-1],
                text=[f"{v:+.3f}" for v in values_s[::-1]],
                textposition="outside",
                textfont=dict(color="#c4c7d4"),
            ))
            fig_shap.update_layout(
                title="SHAP Values — Feature Contributions",
                xaxis_title="SHAP Value (impact on prediction)",
                height=500,
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_shap, use_container_width=True)

            # Explanation text
            pos_features = {k: v for k, v in shap_sorted.items() if v > 0}
            neg_features = {k: v for k, v in shap_sorted.items() if v < 0}

            if pos_features:
                top_pos = list(pos_features.items())[:3]
                st.markdown("**🟢 Features pushing hardness UP:**")
                for fname, val in top_pos:
                    st.markdown(f"- **{fname}**: +{val:.3f}")

            if neg_features:
                top_neg = list(neg_features.items())[:3]
                st.markdown("**🔴 Features pushing hardness DOWN:**")
                for fname, val in top_neg:
                    st.markdown(f"- **{fname}**: {val:.3f}")

    # ── Tab 3: Insights ──
    with tab3:
        st.markdown("### 🧠 AI-Generated Insights")

        importance = get_feature_importance(model_to_explain, explain_model_name)
        insights = generate_insights(importance)

        for insight in insights:
            st.markdown(f'<div class="insight-box">{insight}</div>', unsafe_allow_html=True)

        # Mohs scale comparison
        st.markdown("### 📊 Mohs Hardness Distribution (Training Data)")

        # Load original data for distribution plot
        try:
            from data.data_pipeline import load_training_data, clean_data
            df_raw = clean_data(load_training_data())

            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(
                x=df_raw[TARGET],
                nbinsx=30,
                marker_color="#667eea",
                opacity=0.7,
                name="Training Data",
            ))

            # Add reference lines for Mohs minerals
            for h, mineral in MOHS_REFERENCE.items():
                fig_dist.add_vline(
                    x=h, line_dash="dot", line_color="rgba(255,255,255,0.3)",
                    annotation_text=mineral, annotation_position="top right",
                    annotation_font=dict(size=9, color="#8b8fa3"),
                )

            fig_dist.update_layout(
                title="Hardness Distribution in Training Data",
                xaxis_title="Hardness (Mohs)",
                yaxis_title="Count",
                height=400,
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        except Exception as e:
            st.warning(f"Could not load distribution data: {e}")

        # Minerals reference table
        st.markdown("### 🪨 Real Minerals Reference (From Minerals Database)")
        try:
            minerals_df = load_minerals_data()
            if minerals_df is not None and len(minerals_df) > 0:
                # Show top minerals by hardness
                minerals_sample = minerals_df.sort_values("Mohs Hardness", ascending=False).head(50)
                st.dataframe(minerals_sample, use_container_width=True, hide_index=True)
                st.caption(f"Showing top 50 of {len(minerals_df)} minerals")
        except Exception:
            st.info("Minerals database not available for reference.")
