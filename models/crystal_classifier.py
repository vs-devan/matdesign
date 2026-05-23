import numpy as np
import pandas as pd
import joblib
import json
import os
import sys

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import MODELS_DIR, ensure_dirs
from data.minerals_real_pipeline import (
    build_classifier_matrix,
    CLASSIFIER_FEATURE_NAMES,
    CRYSTAL_SYSTEM_MAP,
    CRYSTAL_LABELS,
)


def train_crystal_classifier():
    ensure_dirs()

    print("Loading classifier dataset (all 3112 minerals)...")
    df = build_classifier_matrix()
    print(f"  {len(df)} minerals with crystal structure labels")
    print("  Crystal system distribution:")
    cs_counts = df["Crystal_Structure"].value_counts().sort_index()
    for cs_val, count in cs_counts.items():
        label = CRYSTAL_LABELS.get(int(cs_val), f"Unknown({cs_val})")
        print(f"    {label:20s}: {count}")

    X_df = df[CLASSIFIER_FEATURE_NAMES].copy()
    X_df["mass_x_density"] = X_df["atomicweight_Average"] * X_df["density_elem_Average"]
    X_df["eneg_x_ie"] = X_df["el_neg_chi_Average"] * X_df["ionenergy_Average"]
    X_df["cov_vdw_ratio"] = X_df["R_cov_Average"] / (X_df["R_vdw_Average"] + 1e-8)
    X_df["volume_per_atom"] = X_df["Molar_Volume"] / (X_df["n_elements"] + 1e-8)
    X_df["zaratio_x_mass"] = X_df["zaratio_Average"] * X_df["atomicweight_Average"]
    X_df["valence_x_eneg"] = X_df["valence_Average"] * X_df["el_neg_chi_Average"]

    aug_feature_names = list(X_df.columns)
    X = X_df.values
    y_raw = df["Crystal_Structure"].values.astype(int)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    from sklearn.ensemble import ExtraTreesClassifier
    rf_clf = ExtraTreesClassifier(
        n_estimators=600,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_clf.fit(X_scaled, y)

    if XGB_AVAILABLE:
        xgb_clf = XGBClassifier(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
        )
        xgb_clf.fit(X_scaled, y)
        main_clf = xgb_clf
    else:
        main_clf = rf_clf

    oof_preds_enc = cross_val_predict(main_clf, X_scaled, y, cv=cv)
    accuracy = float(accuracy_score(y, oof_preds_enc))
    print(f"\n  CV Accuracy: {accuracy:.4f}")

    from collections import Counter
    most_common_enc = Counter(y).most_common(1)[0][0]
    baseline = float(np.mean(y == most_common_enc))
    print(f"  Majority class baseline: {baseline:.4f}")
    print(f"  Improvement over baseline: +{(accuracy - baseline):.4f}")

    oof_preds_raw = le.inverse_transform(oof_preds_enc)
    class_names = [CRYSTAL_LABELS.get(c, str(c)) for c in le.classes_]
    print("\n  Per-class performance (CV):")
    print(classification_report(y_raw, oof_preds_raw, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_raw, oof_preds_raw, labels=sorted(le.classes_))
    cm_df = pd.DataFrame(
        cm,
        index=[CRYSTAL_LABELS.get(c, str(c)) for c in sorted(le.classes_)],
        columns=[CRYSTAL_LABELS.get(c, str(c)) for c in sorted(le.classes_)],
    )

    feat_importance = dict(zip(aug_feature_names, rf_clf.feature_importances_))

    joblib.dump(main_clf, os.path.join(MODELS_DIR, "crystal_classifier.pkl"))
    joblib.dump(rf_clf, os.path.join(MODELS_DIR, "crystal_classifier_rf.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "crystal_clf_scaler.pkl"))
    joblib.dump(imputer, os.path.join(MODELS_DIR, "crystal_clf_imputer.pkl"))
    joblib.dump(le, os.path.join(MODELS_DIR, "crystal_clf_label_encoder.pkl"))
    joblib.dump(aug_feature_names, os.path.join(MODELS_DIR, "crystal_clf_feature_names.pkl"))

    metrics = {
        "cv_accuracy": round(accuracy, 4),
        "majority_baseline": round(baseline, 4),
        "improvement": round(accuracy - baseline, 4),
        "n_samples": len(df),
        "n_classes": int(len(set(y))),
        "classes": [CRYSTAL_LABELS.get(int(c), str(c)) for c in sorted(le.classes_)],
    }
    with open(os.path.join(MODELS_DIR, "crystal_clf_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    cm_df.to_csv(os.path.join(MODELS_DIR, "crystal_clf_confusion_matrix.csv"))

    feat_imp_df = pd.DataFrame(
        sorted(feat_importance.items(), key=lambda x: -x[1]),
        columns=["Feature", "Importance"],
    )
    feat_imp_df.to_csv(os.path.join(MODELS_DIR, "crystal_clf_feature_importance.csv"), index=False)

    print(f"\nClassifier saved to {MODELS_DIR}")
    return main_clf, metrics


def load_crystal_classifier():
    clf_path = os.path.join(MODELS_DIR, "crystal_classifier.pkl")
    scaler_path = os.path.join(MODELS_DIR, "crystal_clf_scaler.pkl")
    imputer_path = os.path.join(MODELS_DIR, "crystal_clf_imputer.pkl")
    le_path = os.path.join(MODELS_DIR, "crystal_clf_label_encoder.pkl")
    if not os.path.exists(clf_path):
        raise FileNotFoundError("Crystal classifier not found. Run: python models/crystal_classifier.py")
    le = joblib.load(le_path) if os.path.exists(le_path) else None
    return (
        joblib.load(clf_path),
        joblib.load(scaler_path),
        joblib.load(imputer_path),
        le,
    )


def load_crystal_clf_metrics():
    path = os.path.join(MODELS_DIR, "crystal_clf_metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def _apply_interaction_features(feat_dict: dict, base_feature_names: list) -> np.ndarray:
    import pandas as pd
    row = {f: feat_dict.get(f, np.nan) for f in base_feature_names}
    df = pd.DataFrame([row])
    df["mass_x_density"] = df["atomicweight_Average"] * df["density_elem_Average"]
    df["eneg_x_ie"] = df["el_neg_chi_Average"] * df["ionenergy_Average"]
    df["cov_vdw_ratio"] = df["R_cov_Average"] / (df["R_vdw_Average"] + 1e-8)
    df["volume_per_atom"] = df["Molar_Volume"] / (df["n_elements"] + 1e-8)
    df["zaratio_x_mass"] = df["zaratio_Average"] * df["atomicweight_Average"]
    df["valence_x_eneg"] = df["valence_Average"] * df["el_neg_chi_Average"]
    return df.values


def predict_crystal_system(feature_values: dict, clf, scaler, imputer, le=None) -> dict:
    saved_names_path = os.path.join(MODELS_DIR, "crystal_clf_feature_names.pkl")
    if os.path.exists(saved_names_path):
        aug_names = joblib.load(saved_names_path)
    else:
        aug_names = CLASSIFIER_FEATURE_NAMES

    X = _apply_interaction_features(feature_values, CLASSIFIER_FEATURE_NAMES)
    import pandas as pd
    row = {f: feature_values.get(f, np.nan) for f in CLASSIFIER_FEATURE_NAMES}
    df_inf = pd.DataFrame([row])
    df_inf["mass_x_density"] = df_inf["atomicweight_Average"] * df_inf["density_elem_Average"]
    df_inf["eneg_x_ie"] = df_inf["el_neg_chi_Average"] * df_inf["ionenergy_Average"]
    df_inf["cov_vdw_ratio"] = df_inf["R_cov_Average"] / (df_inf["R_vdw_Average"] + 1e-8)
    df_inf["volume_per_atom"] = df_inf["Molar_Volume"] / (df_inf["n_elements"] + 1e-8)
    df_inf["zaratio_x_mass"] = df_inf["zaratio_Average"] * df_inf["atomicweight_Average"]
    df_inf["valence_x_eneg"] = df_inf["valence_Average"] * df_inf["el_neg_chi_Average"]

    for col in aug_names:
        if col not in df_inf.columns:
            df_inf[col] = np.nan
    X_aligned = df_inf[aug_names].values

    X_imp = imputer.transform(X_aligned)
    X_scaled = scaler.transform(X_imp)

    proba = clf.predict_proba(X_scaled)[0]
    encoded_classes = clf.classes_

    if le is not None:
        original_classes = le.inverse_transform(encoded_classes)
    else:
        original_classes = encoded_classes

    proba_dict = {
        CRYSTAL_LABELS.get(int(c), str(c)): round(float(p), 4)
        for c, p in zip(original_classes, proba)
    }

    best_idx = int(np.argmax(proba))
    predicted_class = int(original_classes[best_idx])
    predicted_name = CRYSTAL_LABELS.get(predicted_class, str(predicted_class))
    confidence = float(proba[best_idx])

    return {
        "predicted_system": predicted_name,
        "confidence": round(confidence, 4),
        "probabilities": proba_dict,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("  Crystal System Classifier Training")
    print("=" * 60)
    clf, metrics = train_crystal_classifier()
    print("\nDone.")
