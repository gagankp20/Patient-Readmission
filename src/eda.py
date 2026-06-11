"""
EDA chart functions — all return Plotly figures ready for st.plotly_chart().
"""

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = px.colors.qualitative.Safe
DANGER  = "#E63946"
SUCCESS = "#2DC653"
WARN    = "#F4A261"
PRIMARY = "#1D3557"
ACCENT  = "#457B9D"


# ── Summary KPIs ──────────────────────────────────────────────────────────────

def compute_kpis(patients_df: pd.DataFrame, admissions_df: pd.DataFrame) -> dict:
    total_pt  = admissions_df["patient_id"].nunique()
    total_adm = len(admissions_df)
    readmit_rate = admissions_df["readmitted_30d"].mean()
    avg_los   = admissions_df["los_days"].mean()
    return {
        "total_patients":   total_pt,
        "total_admissions": total_adm,
        "readmit_rate":     readmit_rate,
        "avg_los":          avg_los,
    }


# ── Chart 1: Readmission rate by DRG ─────────────────────────────────────────

def chart_readmit_by_drg(admissions_df: pd.DataFrame) -> go.Figure:
    df = (
        admissions_df.groupby("drg_group")["readmitted_30d"]
        .agg(readmit_rate="mean", count="count")
        .reset_index()
        .sort_values("readmit_rate", ascending=True)
    )
    df["readmit_pct"] = (df["readmit_rate"] * 100).round(1)
    df["color"] = df["readmit_pct"].apply(
        lambda x: DANGER if x > 20 else (WARN if x > 12 else SUCCESS)
    )

    fig = go.Figure(go.Bar(
        y=df["drg_group"],
        x=df["readmit_pct"],
        orientation="h",
        marker_color=df["color"],
        text=df["readmit_pct"].astype(str) + "%",
        textposition="outside",
        customdata=df[["count"]],
        hovertemplate="<b>%{y}</b><br>Readmission Rate: %{x:.1f}%<br>Admissions: %{customdata[0]}<extra></extra>",
    ))
    fig.add_vline(x=15.5, line_dash="dash", line_color="gray",
                  annotation_text="National Avg ~15.5%", annotation_position="top right")
    fig.update_layout(
        title="30-Day Readmission Rate by DRG Group",
        xaxis_title="Readmission Rate (%)",
        yaxis_title="",
        height=420,
        margin=dict(l=20, r=60, t=50, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(gridcolor="#eee"),
    )
    return fig


# ── Chart 2: Age distribution by readmission status ──────────────────────────

def chart_age_distribution(admissions_df: pd.DataFrame, patients_df: pd.DataFrame) -> go.Figure:
    df = admissions_df.merge(patients_df[["patient_id","age"]], on="patient_id", how="left")
    readmit_yes = df[df["readmitted_30d"] == 1]["age"]
    readmit_no  = df[df["readmitted_30d"] == 0]["age"]

    fig = go.Figure()
    fig.add_trace(go.Box(
        y=readmit_yes, name="Readmitted", marker_color=DANGER,
        boxpoints="outliers", jitter=0.3, pointpos=-1.5,
    ))
    fig.add_trace(go.Box(
        y=readmit_no, name="Not Readmitted", marker_color=ACCENT,
        boxpoints="outliers", jitter=0.3, pointpos=-1.5,
    ))
    fig.update_layout(
        title="Age Distribution by 30-Day Readmission Status",
        yaxis_title="Patient Age",
        height=380,
        plot_bgcolor="white",
        paper_bgcolor="white",
        yaxis=dict(gridcolor="#eee"),
        showlegend=True,
    )
    return fig


# ── Chart 3: Monthly readmission trend ───────────────────────────────────────

def chart_monthly_trend(admissions_df: pd.DataFrame) -> go.Figure:
    df = admissions_df.copy()
    df["period"] = pd.to_datetime(df["admission_date"]).dt.to_period("M").astype(str)
    trend = (
        df.groupby("period")["readmitted_30d"]
        .agg(rate="mean", count="count")
        .reset_index()
    )
    trend["rate_pct"] = (trend["rate"] * 100).round(2)
    trend["ma3"] = trend["rate_pct"].rolling(3, center=True).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=trend["period"], y=trend["rate_pct"],
        mode="lines+markers", name="Monthly Rate",
        line=dict(color=ACCENT, width=1.5),
        marker=dict(size=5),
        opacity=0.6,
    ))
    fig.add_trace(go.Scatter(
        x=trend["period"], y=trend["ma3"],
        mode="lines", name="3-Month MA",
        line=dict(color=DANGER, width=2.5),
    ))
    fig.add_hline(y=trend["rate_pct"].mean(), line_dash="dot",
                  line_color="gray", annotation_text="Mean")
    fig.update_layout(
        title="Monthly 30-Day Readmission Rate Trend",
        xaxis_title="Month",
        yaxis_title="Readmission Rate (%)",
        height=360,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(gridcolor="#eee", tickangle=45),
        yaxis=dict(gridcolor="#eee"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ── Chart 4: Lab & Clinical Correlation Heatmap (real Kaggle data) ───────────

def chart_labs_heatmap(labs_df: pd.DataFrame, admissions_df: pd.DataFrame) -> go.Figure:
    merged = labs_df.merge(
        admissions_df[["admission_id", "readmitted_30d"]], on="admission_id", how="left"
    )
    lab_cols = [
        "num_lab_procedures", "num_procedures", "num_medications",
        "number_diagnoses", "number_inpatient", "number_emergency",
        "number_outpatient", "num_meds_changed", "readmitted_30d",
    ]
    lab_cols = [c for c in lab_cols if c in merged.columns]
    corr = merged[lab_cols].corr().round(2)

    labels = {
        "num_lab_procedures": "Lab Procedures",
        "num_procedures":     "Procedures",
        "num_medications":    "Medications",
        "number_diagnoses":   "Diagnoses",
        "number_inpatient":   "Prior Inpatient",
        "number_emergency":   "ER Visits",
        "number_outpatient":  "Outpatient Visits",
        "num_meds_changed":   "Meds Changed",
        "readmitted_30d":     "Readmitted",
    }
    axis_labels = [labels.get(c, c) for c in lab_cols]

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=axis_labels, y=axis_labels,
        colorscale="RdBu_r",
        zmid=0,
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont=dict(size=10),
        hoverongaps=False,
    ))
    fig.update_layout(
        title="Clinical Complexity Correlation Matrix",
        height=440,
        xaxis=dict(side="bottom", tickangle=30),
        margin=dict(l=20, r=20, t=50, b=60),
    )
    return fig


def chart_vitals_heatmap(vitals_df: pd.DataFrame, admissions_df: pd.DataFrame) -> go.Figure:
    """Legacy — kept for backward compatibility. Calls chart_labs_heatmap."""
    return chart_labs_heatmap(vitals_df, admissions_df)


# ── Chart 5: Discharge disposition distribution ───────────────────────────────

def chart_disposition_donut(admissions_df: pd.DataFrame) -> go.Figure:
    df = admissions_df.groupby("discharge_disposition").agg(
        count=("admission_id","count"),
        readmit=("readmitted_30d","mean"),
    ).reset_index()
    df["readmit_pct"] = (df["readmit"] * 100).round(1)

    fig = go.Figure(go.Pie(
        labels=df["discharge_disposition"],
        values=df["count"],
        hole=0.45,
        marker_colors=px.colors.qualitative.Pastel,
        textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Readmit Rate: %{customdata:.1f}%<extra></extra>",
        customdata=df["readmit_pct"],
    ))
    fig.update_layout(
        title="Discharge Disposition Mix",
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25),
    )
    return fig


# ── Chart 6: LOS vs readmission scatter ──────────────────────────────────────

def chart_los_vs_readmit(admissions_df: pd.DataFrame) -> go.Figure:
    df = (
        admissions_df.groupby(["drg_group","los_days"])["readmitted_30d"]
        .mean()
        .reset_index()
        .rename(columns={"readmitted_30d": "readmit_rate"})
    )
    df["readmit_pct"] = (df["readmit_rate"] * 100).round(1)

    fig = px.scatter(
        df, x="los_days", y="readmit_pct",
        color="drg_group",
        size="readmit_pct",
        color_discrete_sequence=PALETTE,
        labels={"los_days":"Length of Stay (days)", "readmit_pct":"Readmission Rate (%)"},
        title="Length of Stay vs. Readmission Rate by DRG",
        hover_data=["drg_group"],
    )
    fig.update_layout(
        height=380,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(gridcolor="#eee"),
        yaxis=dict(gridcolor="#eee"),
    )
    return fig


# ── Chart 7: Insurance vs readmission ────────────────────────────────────────

def chart_insurance_readmit(admissions_df: pd.DataFrame, patients_df: pd.DataFrame) -> go.Figure:
    merged = admissions_df.merge(patients_df[["patient_id","insurance"]], on="patient_id", how="left")
    df = (
        merged.groupby("insurance")["readmitted_30d"]
        .agg(rate="mean", count="count")
        .reset_index()
        .sort_values("rate", ascending=False)
    )
    df["rate_pct"] = (df["rate"] * 100).round(1)

    fig = go.Figure(go.Bar(
        x=df["insurance"], y=df["rate_pct"],
        marker_color=[DANGER, WARN, ACCENT, SUCCESS],
        text=df["rate_pct"].astype(str) + "%",
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Readmission Rate: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        title="Readmission Rate by Insurance Type",
        yaxis_title="Readmission Rate (%)",
        height=360,
        plot_bgcolor="white",
        paper_bgcolor="white",
        yaxis=dict(gridcolor="#eee"),
    )
    return fig


# ── Chart 8: SHAP feature importance (model tab) ─────────────────────────────

def chart_shap_importance(importance_df: pd.DataFrame) -> go.Figure:
    df = importance_df.copy().sort_values("mean_abs_shap", ascending=True)
    fig = go.Figure(go.Bar(
        y=df["feature"],
        x=df["mean_abs_shap"],
        orientation="h",
        marker_color=ACCENT,
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title="Top Features by Mean |SHAP| Value",
        xaxis_title="Mean Absolute SHAP Value",
        height=500,
        margin=dict(l=20, r=30, t=50, b=40),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(gridcolor="#eee"),
    )
    return fig


def chart_shap_waterfall(shap_df: pd.DataFrame, expected_value: float, prob: float) -> go.Figure:
    df = shap_df.sort_values("shap_value", ascending=True)
    colors = [DANGER if v > 0 else SUCCESS for v in df["shap_value"]]

    fig = go.Figure(go.Bar(
        y=df["feature"],
        x=df["shap_value"],
        orientation="h",
        marker_color=colors,
        text=df["shap_value"].round(3).astype(str),
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>SHAP: %{x:.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="black", line_width=1)
    fig.update_layout(
        title=f"Patient-Level SHAP Explanation  (Risk Probability: {prob:.1%})",
        xaxis_title="SHAP Value (impact on prediction)",
        height=420,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(gridcolor="#eee"),
    )
    return fig


def chart_roc_curve(y_test, y_prob) -> go.Figure:
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                             name=f"ROC (AUC = {roc_auc:.3f})",
                             line=dict(color=ACCENT, width=2)))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                             name="Random", line=dict(dash="dash", color="gray")))
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=360,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(gridcolor="#eee"),
        yaxis=dict(gridcolor="#eee"),
    )
    return fig


def chart_confusion_matrix(cm: list) -> go.Figure:
    z    = cm
    text = [[str(cell) for cell in row] for row in z]
    labels = ["Not Readmitted", "Readmitted"]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels,
        text=text, texttemplate="%{text}",
        colorscale=[[0,"#eaf4fb"],[1,ACCENT]],
        showscale=False,
    ))
    fig.update_layout(
        title="Confusion Matrix (threshold = 0.30)",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        height=300,
    )
    return fig


def chart_risk_tier_pie(features_df: pd.DataFrame, y_prob_col: str = "risk_prob") -> go.Figure:
    if y_prob_col not in features_df.columns:
        return go.Figure()
    df = features_df.copy()
    df["tier"] = pd.cut(df[y_prob_col], bins=[0, 0.15, 0.30, 1.0],
                        labels=["Low", "Medium", "High"])
    counts = df["tier"].value_counts().reset_index()
    counts.columns = ["tier","count"]

    fig = go.Figure(go.Pie(
        labels=counts["tier"],
        values=counts["count"],
        hole=0.4,
        marker_colors=[SUCCESS, WARN, DANGER],
        textinfo="label+percent",
    ))
    fig.update_layout(title="Patient Risk Tier Distribution", height=320)
    return fig
