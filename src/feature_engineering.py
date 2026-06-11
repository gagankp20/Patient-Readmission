"""
Feature engineering for the readmission risk model.
Adapted for the Kaggle UCI Diabetes 130-US Hospitals dataset.
Joins patients + admissions + labs into a flat ML-ready feature matrix.
"""

import os

import numpy as np
import pandas as pd

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR  = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")

DRG_GROUPS = [
    "Heart Failure", "COPD", "Pneumonia", "Sepsis", "Acute MI",
    "Stroke", "Hip/Knee Replacement", "CKD/Renal Failure",
    "Diabetes Complications", "GI Hemorrhage", "Other",
]
DISPOSITIONS = ["Home", "Home Health", "SNF", "AMA", "Rehab Facility"]
INSURANCES   = ["Medicare", "Medicaid", "Private", "Uninsured", "Unknown"]


def build_feature_matrix(
    patients_df: pd.DataFrame,
    admissions_df: pd.DataFrame,
    labs_df: pd.DataFrame,
) -> pd.DataFrame:

    # ── Merge ──────────────────────────────────────────────────────────────────
    df = admissions_df.merge(
        patients_df[["patient_id", "age", "gender", "insurance",
                     "num_comorbidities", "charlson_index"]],
        on="patient_id", how="left"
    ).merge(labs_df, on=["admission_id", "patient_id"], how="left")

    # ── Demographic features ───────────────────────────────────────────────────
    df["is_male"]        = (df["gender"].str.strip() == "Male").astype(int)
    df["age_over65"]     = (df["age"] >= 65).astype(int)
    df["age_over80"]     = (df["age"] >= 80).astype(int)

    # ── Insurance features ─────────────────────────────────────────────────────
    for ins in INSURANCES:
        df[f"ins_{ins.lower()}"] = (df["insurance"] == ins).astype(int)

    # ── DRG one-hot ────────────────────────────────────────────────────────────
    for drg in DRG_GROUPS:
        col = "drg_" + drg.lower().replace("/", "_").replace(" ", "_")
        df[col] = (df["drg_group"] == drg).astype(int)

    # ── Disposition one-hot ────────────────────────────────────────────────────
    for disp in DISPOSITIONS:
        col = "disp_" + disp.lower().replace(" ", "_")
        df[col] = (df["discharge_disposition"] == disp).astype(int)

    # ── LOS features ───────────────────────────────────────────────────────────
    df["los_log"]  = np.log1p(df["los_days"])
    df["los_gt7"]  = (df["los_days"] > 7).astype(int)

    # ── Prior utilization features ─────────────────────────────────────────────
    df["has_prior_admission"]   = (df["prior_admissions_12m"] > 0).astype(int)
    df["multi_prior_admission"] = (df["prior_admissions_12m"] >= 2).astype(int)
    df["has_emergency_visit"]   = (df["number_emergency"] > 0).astype(int)
    df["frequent_er"]           = (df["number_emergency"] >= 2).astype(int)
    df["has_outpatient_visit"]  = (df["number_outpatient"] > 0).astype(int)
    df["total_prior_visits"]    = (
        df["prior_admissions_12m"] +
        df["number_emergency"].fillna(0) +
        df["number_outpatient"].fillna(0)
    )

    # ── Lab & medication complexity features ───────────────────────────────────
    df["high_lab_burden"]   = (df["num_lab_procedures"] > 50).astype(int)
    df["high_med_burden"]   = (df["num_medications"] > 15).astype(int)
    df["high_procedure_ct"] = (df["num_procedures"] > 3).astype(int)
    df["complex_case"]      = (df["number_diagnoses"] > 7).astype(int)
    df["meds_changed"]      = (df["num_meds_changed"] > 0).astype(int)
    df["many_meds_changed"] = (df["num_meds_changed"] >= 3).astype(int)

    # ── Lab result features ────────────────────────────────────────────────────
    df["A1c_abnormal"]   = df["A1c_cat"].isin([">7", ">8"]).astype(int)    \
        if "A1c_cat" in df.columns else 0
    df["A1c_tested"]     = (df["A1c_cat"] != "None").astype(int)            \
        if "A1c_cat" in df.columns else 0
    df["glucose_high"]   = df["glucose_serum_cat"].isin([">200", ">300"]).astype(int) \
        if "glucose_serum_cat" in df.columns else 0
    df["glucose_tested"] = (df["glucose_serum_cat"] != "None").astype(int)  \
        if "glucose_serum_cat" in df.columns else 0

    # ── Medication features ────────────────────────────────────────────────────
    df["on_insulin"]     = df["on_insulin"].fillna(0).astype(int)           \
        if "on_insulin" in df.columns else 0
    df["on_diabetes_med"]= df["on_diabetes_med"].fillna(0).astype(int)      \
        if "on_diabetes_med" in df.columns else 0
    df["med_change_flag"]= (df["med_change_flag"] == "Ch").astype(int)      \
        if "med_change_flag" in df.columns else 0

    # ── Temporal features ──────────────────────────────────────────────────────
    df["q4_admission"]   = (df["admission_quarter"] == "Q4").astype(int)

    # ── Comorbidity features ───────────────────────────────────────────────────
    df["high_comorbidity"] = (df["charlson_index"] >= 4).astype(int)

    # ── Final feature list ─────────────────────────────────────────────────────
    base_cols = [
        "age", "is_male", "age_over65", "age_over80",
        "num_comorbidities", "charlson_index", "high_comorbidity",
        "los_days", "los_log", "los_gt7",
        "prior_admissions_12m", "has_prior_admission", "multi_prior_admission",
        "number_emergency", "has_emergency_visit", "frequent_er",
        "number_outpatient", "has_outpatient_visit", "total_prior_visits",
        "num_lab_procedures", "high_lab_burden",
        "num_procedures", "high_procedure_ct",
        "num_medications", "high_med_burden",
        "number_diagnoses", "complex_case",
        "num_meds_changed", "meds_changed", "many_meds_changed",
        "A1c_abnormal", "A1c_tested",
        "glucose_high", "glucose_tested",
        "on_insulin", "on_diabetes_med", "med_change_flag",
        "q4_admission",
    ]
    drg_cols  = ["drg_" + d.lower().replace("/","_").replace(" ","_") for d in DRG_GROUPS]
    disp_cols = ["disp_" + d.lower().replace(" ","_") for d in DISPOSITIONS]
    ins_cols  = [f"ins_{i.lower()}" for i in INSURANCES]
    feature_cols = base_cols + drg_cols + disp_cols + ins_cols

    df["target"] = df["readmitted_30d"].astype(int)

    keep = ["admission_id", "patient_id", "drg_group", "discharge_disposition",
            "admission_date", "discharge_date"] + feature_cols + ["target"]
    return df[[c for c in keep if c in df.columns]].fillna(0).copy()


def get_feature_names(features_df: pd.DataFrame) -> list:
    exclude = {"admission_id", "patient_id", "drg_group", "discharge_disposition",
               "admission_date", "discharge_date", "target"}
    return [c for c in features_df.columns if c not in exclude]


def build_and_save(patients_df=None, admissions_df=None, labs_df=None,
                   force: bool = False) -> pd.DataFrame:
    os.makedirs(PROC_DIR, exist_ok=True)
    out_path = os.path.join(PROC_DIR, "features.csv")

    if not force and os.path.exists(out_path):
        return pd.read_csv(out_path)

    if patients_df is None:
        patients_df   = pd.read_csv(os.path.join(RAW_DIR, "patients.csv"))
        admissions_df = pd.read_csv(os.path.join(RAW_DIR, "admissions.csv"))
        labs_df       = pd.read_csv(os.path.join(RAW_DIR, "labs.csv"))

    df = build_feature_matrix(patients_df, admissions_df, labs_df)
    df.to_csv(out_path, index=False)
    print(f"[FeatureEng] Saved {len(df):,} rows x {len(df.columns)} cols → {out_path}")
    return df
