"""
XGBoost readmission risk model with SHAP explainability.
Trains on the feature matrix, persists artifacts, and provides
prediction + explanation helpers for the Streamlit dashboard.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR   = os.path.join(ROOT, "data", "processed")
MODEL_DIR  = os.path.join(ROOT, "models")

MODEL_PATH    = os.path.join(MODEL_DIR, "xgb_model.joblib")
EXPLAINER_PATH= os.path.join(MODEL_DIR, "shap_explainer.joblib")
FEAT_PATH     = os.path.join(MODEL_DIR, "feature_names.json")
METRICS_PATH  = os.path.join(MODEL_DIR, "metrics.json")

RISK_THRESHOLDS = {"Low": 0.15, "Medium": 0.30, "High": 1.0}


def _risk_tier(prob: float) -> str:
    if prob < RISK_THRESHOLDS["Low"]:
        return "Low"
    elif prob < RISK_THRESHOLDS["Medium"]:
        return "Medium"
    return "High"


def train(features_df: pd.DataFrame) -> dict:
    os.makedirs(MODEL_DIR, exist_ok=True)

    exclude = {"admission_id", "patient_id", "drg_group", "discharge_disposition",
               "admission_date", "discharge_date", "target"}
    feat_cols = [c for c in features_df.columns if c not in exclude]

    X = features_df[feat_cols].fillna(0).astype(float)
    y = features_df["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scale_pos_weight = (y_train == 0).sum() / max(1, (y_train == 1).sum())

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=42,
        use_label_encoder=False,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.30).astype(int)

    metrics = {
        "auc":       round(float(roc_auc_score(y_test, y_prob)), 4),
        "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_train":   int(len(X_train)),
        "n_test":    int(len(X_test)),
        "readmit_rate_train": round(float(y_train.mean()), 4),
    }

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(explainer, EXPLAINER_PATH)
    with open(FEAT_PATH, "w") as f:
        json.dump(feat_cols, f)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f)

    mean_abs_shap = pd.Series(
        np.abs(shap_values.values).mean(axis=0), index=feat_cols
    ).sort_values(ascending=False)

    print(f"[Model] AUC={metrics['auc']:.3f}  Recall={metrics['recall']:.3f}  F1={metrics['f1']:.3f}")
    return {
        "model":     model,
        "explainer": explainer,
        "metrics":   metrics,
        "feature_names": feat_cols,
        "shap_importance": mean_abs_shap,
        "X_test":    X_test,
        "y_test":    y_test,
        "y_prob":    y_prob,
    }


def load_artifacts() -> dict:
    model     = joblib.load(MODEL_PATH)
    explainer = joblib.load(EXPLAINER_PATH)
    with open(FEAT_PATH) as f:
        feat_cols = json.load(f)
    with open(METRICS_PATH) as f:
        metrics = json.load(f)
    return {"model": model, "explainer": explainer,
            "feature_names": feat_cols, "metrics": metrics}


def load_or_train(features_df: pd.DataFrame = None, force: bool = False) -> dict:
    if not force and all(os.path.exists(p) for p in [MODEL_PATH, EXPLAINER_PATH, FEAT_PATH, METRICS_PATH]):
        return load_artifacts()
    if features_df is None:
        features_df = pd.read_csv(os.path.join(PROC_DIR, "features.csv"))
    return train(features_df)


def predict_single(model, feature_names: list, row: pd.Series) -> dict:
    X = row[feature_names].fillna(0).values.reshape(1, -1)
    prob = float(model.predict_proba(X)[0, 1])
    return {"probability": round(prob, 4), "risk_tier": _risk_tier(prob)}


def shap_waterfall_data(explainer, feature_names: list, row: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame([row[feature_names].fillna(0).values], columns=feature_names)
    sv = explainer(X)
    df = pd.DataFrame({
        "feature":    feature_names,
        "shap_value": sv.values[0],
    }).sort_values("shap_value", key=abs, ascending=False).head(15)
    df["direction"] = df["shap_value"].apply(lambda x: "Increases Risk" if x > 0 else "Decreases Risk")
    return df


def shap_summary_data(explainer, feature_names: list, X_sample: pd.DataFrame,
                       top_n: int = 20) -> pd.DataFrame:
    sv = explainer(X_sample[feature_names].fillna(0))
    importance = pd.DataFrame({
        "feature":         feature_names,
        "mean_abs_shap":   np.abs(sv.values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).head(top_n)
    return importance
