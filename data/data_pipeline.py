"""
Data pipeline: loading, cleaning, scaling, and splitting datasets.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import FEATURE_NAMES, TARGET, TRAIN_CSV, MINERALS_CSV, MODELS_DIR, ensure_dirs


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered interaction/ratio features to the raw feature set.
    Must be applied consistently during training and inference.
    """
    df = df.copy()
    df["electron_density_ratio"] = df["allelectrons_Total"] / (df["density_Total"] + 1e-8)
    df["ionenergy_x_elneg"] = df["ionenergy_Average"] * df["el_neg_chi_Average"]
    df["weight_x_density"] = df["atomicweight_Average"] * df["density_Average"]
    df["cov_to_vdw_ratio"] = df["R_cov_element_Average"] / (df["R_vdw_element_Average"] + 1e-8)
    df["electrons_per_vole"] = df["allelectrons_Average"] / (df["val_e_Average"] + 1e-8)
    df["density_ratio"] = df["density_Total"] / (df["density_Average"] + 1e-8)
    df["ionenergy_sq"] = df["ionenergy_Average"] ** 2
    df["elneg_sq"] = df["el_neg_chi_Average"] ** 2
    return df


ENGINEERED_FEATURES = [
    "electron_density_ratio", "ionenergy_x_elneg", "weight_x_density",
    "cov_to_vdw_ratio", "electrons_per_vole", "density_ratio",
    "ionenergy_sq", "elneg_sq",
]
ALL_FEATURE_NAMES = FEATURE_NAMES + ENGINEERED_FEATURES



def load_training_data(path: str = None) -> pd.DataFrame:
    """Load the synthetic training dataset."""
    path = path or TRAIN_CSV
    df = pd.read_csv(path)
    # Drop the id column if present
    if "id" in df.columns:
        df = df.drop(columns=["id"])
    return df


def load_minerals_data(path: str = None) -> pd.DataFrame:
    """Load the real minerals database for reference/validation."""
    path = path or MINERALS_CSV
    df = pd.read_csv(path)
    # Extract relevant columns: Name, Mohs Hardness
    cols_of_interest = []
    if "Name" in df.columns:
        cols_of_interest.append("Name")
    if "Mohs Hardness" in df.columns:
        cols_of_interest.append("Mohs Hardness")
    if cols_of_interest:
        minerals = df[cols_of_interest].copy()
        minerals = minerals.dropna(subset=["Mohs Hardness"])
        minerals = minerals[minerals["Mohs Hardness"] > 0]
        return minerals
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and basic cleaning."""
    # Keep only the features and target we need
    cols = [c for c in FEATURE_NAMES + [TARGET] if c in df.columns]
    df = df[cols].copy()

    # Replace zeros in certain columns that shouldn't be zero (likely missing)
    # allelectrons_Total = 0 and all features = 0 → drop these rows
    mask_all_zero = (df[FEATURE_NAMES] == 0).all(axis=1)
    df = df[~mask_all_zero]

    # Median imputation for any remaining NaN
    for col in FEATURE_NAMES:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Drop rows where target is missing
    df = df.dropna(subset=[TARGET])

    return df.reset_index(drop=True)


def remove_outliers(df: pd.DataFrame, factor: float = 3.0) -> pd.DataFrame:
    """Remove extreme outliers using IQR method (conservative factor)."""
    df_clean = df.copy()
    for col in FEATURE_NAMES:
        if col in df_clean.columns:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - factor * IQR
            upper = Q3 + factor * IQR
            df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]
    return df_clean.reset_index(drop=True)


def prepare_data(test_size: float = 0.2, random_state: int = 42, remove_outlier: bool = True):
    """
    Full pipeline: load → clean → (optional outlier removal) → scale → split.

    Returns:
        X_train, X_test, y_train, y_test, scaler, feature_bounds, df_clean
    """
    ensure_dirs()

    # Load and clean
    df = load_training_data()
    df = clean_data(df)

    if remove_outlier:
        df = remove_outliers(df, factor=3.0)

    X = df[FEATURE_NAMES].values
    y = df[TARGET].values

    # Compute feature bounds (for inverse design constraints)
    feature_bounds = {}
    for i, name in enumerate(FEATURE_NAMES):
        feature_bounds[name] = (float(df[name].min()), float(df[name].max()))

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state
    )

    # Save scaler and bounds
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(feature_bounds, os.path.join(MODELS_DIR, "feature_bounds.pkl"))

    # Also save the median values for defaults
    medians = {name: float(df[name].median()) for name in FEATURE_NAMES}
    joblib.dump(medians, os.path.join(MODELS_DIR, "feature_medians.pkl"))

    return X_train, X_test, y_train, y_test, scaler, feature_bounds, df


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, bounds, df = prepare_data()
    print(f"Dataset cleaned: {len(df)} samples")
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"Hardness range: {y_train.min():.1f} – {y_train.max():.1f}")
    print(f"\nFeature bounds:")
    for name, (lo, hi) in bounds.items():
        print(f"  {name:30s}: [{lo:.4f}, {hi:.4f}]")
