import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.chemistry import ELEMENT_DATA

MINERALS_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Minerals_Database.csv")

CRYSTAL_SYSTEM_MAP = {
    0.0: "Amorphous / Unknown",
    1.0: "Triclinic",
    2.0: "Monoclinic",
    3.0: "Orthorhombic",
    4.0: "Tetragonal",
    5.0: "Trigonal",
    6.0: "Hexagonal",
    7.0: "Cubic",
}

CRYSTAL_LABELS = {
    1: "Triclinic",
    2: "Monoclinic",
    3: "Orthorhombic",
    4: "Tetragonal",
    5: "Trigonal",
    6: "Hexagonal",
    7: "Cubic",
}

NAME_TO_SYM = {data["name"]: sym for sym, data in ELEMENT_DATA.items()}
NAME_TO_SYM["Aluminium"] = "Al"

REAL_FEATURE_NAMES = [
    "allelectrons_Total",
    "allelectrons_Average",
    "atomicweight_Average",
    "ionenergy_Average",
    "ionenergy_max",
    "el_neg_chi_Average",
    "el_neg_chi_range",
    "R_vdw_Average",
    "R_cov_Average",
    "zaratio_Average",
    "density_elem_Average",
    "valence_Average",
    "n_elements",
    "Specific_Gravity",
    "Crystal_Structure",
    "Molar_Mass",
    "Molar_Volume",
]

CLASSIFIER_FEATURE_NAMES = [
    "allelectrons_Total",
    "allelectrons_Average",
    "atomicweight_Average",
    "ionenergy_Average",
    "ionenergy_max",
    "el_neg_chi_Average",
    "el_neg_chi_range",
    "R_vdw_Average",
    "R_cov_Average",
    "zaratio_Average",
    "density_elem_Average",
    "valence_Average",
    "n_elements",
    "Molar_Mass",
    "Molar_Volume",
]


def _extract_composition_features(row, elem_cols):
    composition = {}
    for col in elem_cols:
        val = row.get(col, 0)
        if val and val > 0:
            sym = NAME_TO_SYM.get(col)
            if sym and sym in ELEMENT_DATA:
                composition[sym] = float(val)

    if not composition:
        return None

    total_atoms = sum(composition.values())

    Z_total = 0.0
    wt_val_e = 0.0
    wt_weight = 0.0
    wt_ionenergy = 0.0
    wt_el_neg = 0.0
    wt_r_vdw = 0.0
    wt_r_cov = 0.0
    wt_zaratio = 0.0
    wt_density = 0.0

    el_neg_vals = []
    ionenergy_vals = []

    for sym, count in composition.items():
        el = ELEMENT_DATA[sym]
        Z_total += el["Z"] * count
        wt_val_e += el["val_e"] * count
        wt_weight += el["atomic_weight"] * count
        wt_ionenergy += el["ionenergy"] * count
        wt_el_neg += el["el_neg_chi"] * count
        wt_r_vdw += el["R_vdw"] * count
        wt_r_cov += el["R_cov"] * count
        za = el["Z"] / el["atomic_weight"] if el["atomic_weight"] > 0 else 0.0
        wt_zaratio += za * count
        wt_density += el["density"] * count
        if el["el_neg_chi"] > 0:
            el_neg_vals.append(el["el_neg_chi"])
        if el["ionenergy"] > 0:
            ionenergy_vals.append(el["ionenergy"])

    return {
        "allelectrons_Total": Z_total,
        "allelectrons_Average": Z_total / total_atoms,
        "atomicweight_Average": wt_weight / total_atoms,
        "ionenergy_Average": wt_ionenergy / total_atoms,
        "ionenergy_max": max(ionenergy_vals) if ionenergy_vals else 0.0,
        "el_neg_chi_Average": wt_el_neg / total_atoms,
        "el_neg_chi_range": (max(el_neg_vals) - min(el_neg_vals)) if len(el_neg_vals) > 1 else 0.0,
        "R_vdw_Average": wt_r_vdw / total_atoms,
        "R_cov_Average": wt_r_cov / total_atoms,
        "zaratio_Average": wt_zaratio / total_atoms,
        "density_elem_Average": wt_density / total_atoms,
        "valence_Average": wt_val_e / total_atoms,
        "n_elements": len(composition),
    }


def build_real_feature_matrix():
    df = pd.read_csv(MINERALS_CSV)
    elem_cols = list(df.columns[9:127])

    records = []
    for _, row in df.iterrows():
        hardness = float(row["Mohs Hardness"])
        if hardness <= 0:
            continue

        comp_feats = _extract_composition_features(row, elem_cols)
        if comp_feats is None:
            continue

        sg = float(row["Specific Gravity"])
        comp_feats["Specific_Gravity"] = sg if sg > 0 else np.nan

        cs = float(row["Crystal Structure"])
        comp_feats["Crystal_Structure"] = cs if cs >= 0 else np.nan

        comp_feats["Molar_Mass"] = float(row["Molar Mass"])
        comp_feats["Molar_Volume"] = float(row["Molar Volume"])
        comp_feats["Name"] = row["Name"]
        comp_feats["Mohs_Hardness"] = hardness

        records.append(comp_feats)

    feat_df = pd.DataFrame(records)

    sg_median = feat_df["Specific_Gravity"].median()
    feat_df["Specific_Gravity"] = feat_df["Specific_Gravity"].fillna(sg_median)

    cs_median = feat_df["Crystal_Structure"].median()
    feat_df["Crystal_Structure"] = feat_df["Crystal_Structure"].fillna(cs_median)

    return feat_df.reset_index(drop=True)


def build_classifier_matrix():
    df = pd.read_csv(MINERALS_CSV)
    elem_cols = list(df.columns[9:127])

    records = []
    for _, row in df.iterrows():
        cs = float(row["Crystal Structure"])
        if cs <= 0:
            continue

        comp_feats = _extract_composition_features(row, elem_cols)
        if comp_feats is None:
            continue

        comp_feats["Molar_Mass"] = float(row["Molar Mass"])
        comp_feats["Molar_Volume"] = float(row["Molar Volume"])
        comp_feats["Crystal_Structure"] = cs
        comp_feats["Name"] = row["Name"]

        records.append(comp_feats)

    return pd.DataFrame(records).reset_index(drop=True)


def get_feature_description(fname):
    descriptions = {
        "allelectrons_Total": "Total electron count in formula unit",
        "allelectrons_Average": "Mean electrons per atom",
        "atomicweight_Average": "Mean atomic mass (g/mol)",
        "ionenergy_Average": "Mean first ionization energy (eV)",
        "ionenergy_max": "Maximum ionization energy among elements present (eV)",
        "el_neg_chi_Average": "Mean Pauling electronegativity",
        "el_neg_chi_range": "Electronegativity range (max - min) — proxy for bond ionicity",
        "R_vdw_Average": "Mean Van der Waals radius (A)",
        "R_cov_Average": "Mean covalent radius (A)",
        "zaratio_Average": "Mean atomic number to mass ratio (Z/A)",
        "density_elem_Average": "Mean elemental density (g/cm3)",
        "valence_Average": "Mean valence electron count",
        "n_elements": "Number of distinct elements in formula unit",
        "Specific_Gravity": "Measured specific gravity of mineral",
        "Crystal_Structure": "Crystal system (ordinal: 1=Triclinic ... 7=Cubic)",
        "Molar_Mass": "Formula unit molar mass (g/mol)",
        "Molar_Volume": "Molar volume (cm3/mol)",
    }
    return descriptions.get(fname, fname)
