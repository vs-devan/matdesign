"""
Shared constants and utility functions for the Material Design Platform.
"""

import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
MINERALS_CSV = os.path.join(BASE_DIR, "Minerals_Database.csv")

# ─── Feature definitions ────────────────────────────────────────────────────
FEATURE_NAMES = [
    "allelectrons_Total",
    "density_Total",
    "allelectrons_Average",
    "val_e_Average",
    "atomicweight_Average",
    "ionenergy_Average",
    "el_neg_chi_Average",
    "R_vdw_element_Average",
    "R_cov_element_Average",
    "zaratio_Average",
    "density_Average",
]

FEATURE_DESCRIPTIONS = {
    "allelectrons_Total": "Total electrons in compound",
    "density_Total": "Total density of compound",
    "allelectrons_Average": "Average electrons per atom",
    "val_e_Average": "Average valence electrons",
    "atomicweight_Average": "Average atomic weight",
    "ionenergy_Average": "Average ionization energy (eV)",
    "el_neg_chi_Average": "Average electronegativity (Pauling)",
    "R_vdw_element_Average": "Average Van der Waals radius (Å)",
    "R_cov_element_Average": "Average covalent radius (Å)",
    "zaratio_Average": "Average atomic number ratio",
    "density_Average": "Average density (g/cm³)",
}

TARGET = "Hardness"

# ─── Model names ─────────────────────────────────────────────────────────────
MODEL_NAMES = ["Linear Regression", "Random Forest", "XGBoost"]

# ─── Mohs scale reference ───────────────────────────────────────────────────
MOHS_REFERENCE = {
    1: "Talc",
    2: "Gypsum",
    3: "Calcite",
    4: "Fluorite",
    5: "Apatite",
    6: "Orthoclase",
    7: "Quartz",
    8: "Topaz",
    9: "Corundum",
    10: "Diamond",
}


def ensure_dirs():
    """Create necessary directories if they don't exist."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)


def hardness_to_mineral(hardness: float) -> str:
    """Map a hardness value to the closest Mohs reference mineral."""
    closest = min(MOHS_REFERENCE.keys(), key=lambda k: abs(k - hardness))
    return f"~{MOHS_REFERENCE[closest]} ({closest})"
