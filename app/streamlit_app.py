"""
ClinicalPulse — Patient Readmission Risk Intelligence Platform
Streamlit dashboard with 4 tabs:
  1. EDA Dashboard       — population analytics & trend charts
  2. Risk Model          — XGBoost predictions, ROC, SHAP
  3. RAG Query Interface — natural language search across clinical notes
  4. Patient Deep-Dive   — per-patient risk profile + RAG-augmented insights
"""

import os
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_loader import load_all_data
from eda import (
    chart_age_distribution, chart_confusion_matrix, chart_disposition_donut,
    chart_insurance_readmit, chart_labs_heatmap, chart_los_vs_readmit,
    chart_monthly_trend, chart_roc_curve, chart_readmit_by_drg,
    chart_shap_importance, chart_shap_waterfall, chart_risk_tier_pie, compute_kpis,
)
from feature_engineering import build_and_save, get_feature_names
from model import load_or_train, predict_single, shap_summary_data, shap_waterfall_data
from rag_pipeline import ClinicalRAG, build_index

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ClinicalPulse",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main { background-color: #f8fafc; }
    .stMetric { background: white; border-radius: 8px; padding: 12px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }
    .stMetric label { color: #6b7280 !important; font-size: 0.8rem !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { border-radius: 6px 6px 0 0; font-weight: 600; }
    .risk-card { padding: 16px; border-radius: 10px; text-align: center; margin: 4px; }
    .risk-high { background: #fee2e2; border: 2px solid #ef4444; }
    .risk-medium { background: #fef3c7; border: 2px solid #f59e0b; }
    .risk-low { background: #dcfce7; border: 2px solid #22c55e; }
    h1 { color: #1d3557; }
    .block-container { padding-top: 1.5rem; }
    .stAlert { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Initialization ────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data():
    data = load_all_data()
    features = build_and_save(
        patients_df=data["patients"],
        admissions_df=data["admissions"],
        labs_df=data["labs"],
    )
    return data["patients"], data["admissions"], data["labs"], data["notes"], features


@st.cache_resource(show_spinner=False)
def load_model(features_path):
    features = pd.read_csv(features_path)
    artifacts = load_or_train(features)

    # Score full dataset
    feat_cols = artifacts["feature_names"]
    features_df = pd.read_csv(features_path)
    X_all = features_df[feat_cols].fillna(0)
    features_df["risk_prob"] = artifacts["model"].predict_proba(X_all)[:, 1]

    # Compute SHAP summary on a 500-row sample
    sample = features_df.sample(min(500, len(features_df)), random_state=42)
    shap_imp = shap_summary_data(artifacts["explainer"], feat_cols, sample, top_n=20)

    # ROC data needs y_test and y_prob — re-run inference on test split
    from sklearn.model_selection import train_test_split
    X = features_df[feat_cols].fillna(0)
    y = features_df["target"].astype(int)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    y_prob = artifacts["model"].predict_proba(X_test)[:, 1]

    return artifacts, features_df, shap_imp, X_test, y_test, y_prob


@st.cache_resource(show_spinner=False)
def load_rag():
    return ClinicalRAG(vectorstore=build_index())


# ── Sidebar ───────────────────────────────────────────────────────────────────

def sidebar(admissions_df, patients_df):
    st.sidebar.image(
        "https://img.icons8.com/color/96/hospital.png",
        width=60,
    )
    st.sidebar.markdown("## ClinicalPulse")
    st.sidebar.markdown("*Patient Readmission Intelligence*")
    st.sidebar.divider()

    drg_options = ["All"] + sorted(admissions_df["drg_group"].unique().tolist())
    selected_drg = st.sidebar.selectbox("Filter by DRG Group", drg_options)

    year_options = ["All"] + sorted(admissions_df["admission_year"].unique().tolist(), reverse=True)
    selected_year = st.sidebar.selectbox("Filter by Admission Year", year_options)

    return selected_drg, selected_year


def sidebar_metrics(filtered_adm, patients_df):
    st.sidebar.divider()
    total_adm = len(filtered_adm)
    readmit_n = filtered_adm["readmitted_30d"].sum()
    unique_pts = filtered_adm["patient_id"].nunique()
    st.sidebar.metric("Total Admissions", f"{total_adm:,}")
    st.sidebar.metric("30-Day Readmissions", f"{int(readmit_n):,}")
    st.sidebar.metric("Overall Rate", f"{readmit_n/total_adm:.1%}")
    st.sidebar.metric("Unique Patients", f"{unique_pts:,}")
    st.sidebar.divider()
    st.sidebar.caption("Data: Synthetic (MIMIC-IV structure) | Stack: XGBoost · ChromaDB · LangChain · Streamlit")


def _filter(admissions_df, drg, year):
    df = admissions_df.copy()
    if drg != "All":
        df = df[df["drg_group"] == drg]
    if year != "All":
        df = df[df["admission_year"] == int(year)]
    return df


# ── Tab 1: EDA ────────────────────────────────────────────────────────────────

def tab_eda(patients_df, admissions_df, labs_df, filtered_adm):
    st.markdown("### Population Analytics")
    st.caption("Data source: UCI Diabetes 130-US Hospitals Dataset (Kaggle) | Notes: MTSamples.com")

    kpis = compute_kpis(patients_df, filtered_adm)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unique Patients",    f"{kpis['total_patients']:,}")
    c2.metric("Total Admissions",   f"{kpis['total_admissions']:,}")
    c3.metric("30-Day Readmit Rate",f"{kpis['readmit_rate']:.1%}",
              delta=f"{kpis['readmit_rate'] - 0.155:.1%} vs national avg",
              delta_color="inverse")
    c4.metric("Avg Length of Stay", f"{kpis['avg_los']:.1f} days")

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(chart_readmit_by_drg(filtered_adm), use_container_width=True)
    with col_b:
        st.plotly_chart(chart_age_distribution(filtered_adm, patients_df), use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.plotly_chart(chart_monthly_trend(filtered_adm), use_container_width=True)
    with col_d:
        st.plotly_chart(chart_disposition_donut(filtered_adm), use_container_width=True)

    col_e, col_f = st.columns(2)
    with col_e:
        st.plotly_chart(chart_labs_heatmap(labs_df, filtered_adm), use_container_width=True)
    with col_f:
        st.plotly_chart(chart_insurance_readmit(filtered_adm, patients_df), use_container_width=True)

    with st.expander("Raw Admissions Data"):
        st.dataframe(
            filtered_adm[["admission_id","patient_id","admission_date","drg_group",
                           "los_days","discharge_disposition","readmitted_30d"]].head(200),
            use_container_width=True,
        )


# ── Tab 2: Risk Model ─────────────────────────────────────────────────────────

def tab_risk_model(artifacts, features_df, shap_imp, X_test, y_test, y_prob):
    st.markdown("### XGBoost Readmission Risk Model")
    metrics = artifacts["metrics"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("AUC-ROC",   f"{metrics['auc']:.3f}")
    c2.metric("Accuracy",  f"{metrics['accuracy']:.1%}")
    c3.metric("Precision", f"{metrics['precision']:.1%}")
    c4.metric("Recall",    f"{metrics['recall']:.1%}")
    c5.metric("F1 Score",  f"{metrics['f1']:.3f}")

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(chart_roc_curve(y_test, y_prob), use_container_width=True)
    with col_b:
        st.plotly_chart(chart_confusion_matrix(metrics["confusion_matrix"]), use_container_width=True)
        st.plotly_chart(chart_risk_tier_pie(features_df), use_container_width=True)

    st.plotly_chart(chart_shap_importance(shap_imp), use_container_width=True)

    st.markdown("#### Model Details")
    st.info(
        f"**Algorithm:** XGBoost (n_estimators=300, max_depth=5, lr=0.05)  |  "
        f"**Train set:** {metrics['n_train']:,} admissions  |  "
        f"**Test set:** {metrics['n_test']:,} admissions  |  "
        f"**Train readmission rate:** {metrics['readmit_rate_train']:.1%}  |  "
        f"**Decision threshold:** 0.30 (optimized for recall)"
    )


# ── Tab 3: RAG Query ──────────────────────────────────────────────────────────

def tab_rag_query(rag: ClinicalRAG, admissions_df):
    st.markdown("### Clinical Notes — RAG Query Interface")
    st.markdown(
        "Ask natural language questions across **clinical discharge notes**. "
        "The system retrieves relevant note sections using semantic similarity."
    )

    col_q, col_f = st.columns([3, 1])
    with col_q:
        query = st.text_input(
            "Enter your clinical question",
            placeholder="e.g. What are the most common readmission risk factors in heart failure patients?",
        )
    with col_f:
        drg_opts = ["All"] + sorted(admissions_df["drg_group"].unique().tolist())
        drg_filter = st.selectbox("DRG Filter", drg_opts, key="rag_drg")
        compliance_filter = st.selectbox("Compliance Filter",
                                         ["All","compliant","partially compliant","non-compliant"],
                                         key="rag_comp")

    k = st.slider("Number of passages to retrieve", 3, 10, 5)

    example_queries = [
        "What readmission risk factors appear most in non-compliant patients?",
        "Which COPD patients had poor medication adherence at discharge?",
        "What social determinants contributed to hospital readmissions?",
        "Summarize discharge instructions for heart failure patients discharged to SNF",
        "What complications led to readmission in sepsis patients?",
    ]
    st.markdown("**Example queries:**")
    cols = st.columns(len(example_queries))
    for i, eq in enumerate(example_queries):
        if cols[i].button(f"Q{i+1}", help=eq, use_container_width=True):
            st.session_state["rag_query_text"] = eq

    if "rag_query_text" in st.session_state:
        query = st.session_state["rag_query_text"]

    if st.button("Search Clinical Notes", type="primary", disabled=not query):
        with st.spinner("Retrieving relevant note passages..."):
            result = rag.query(
                question=query,
                k=k,
                drg_filter=drg_filter if drg_filter != "All" else None,
                compliance_filter=compliance_filter if compliance_filter != "All" else None,
            )

        st.markdown("#### Response")
        llm_badge = "🤖 AI-Generated" if result["llm_used"] else "📋 Retrieved Context"
        st.info(f"{llm_badge}")
        st.markdown(result["answer"])

        st.markdown("#### Retrieved Source Passages")
        for i, doc in enumerate(result["sources"], 1):
            m = doc.metadata
            readmit_label = "🔴 Readmitted" if m.get("readmitted") == "1" else "🟢 Not Readmitted"
            tier_label = {"non-compliant":"🔴","partially compliant":"🟡","compliant":"🟢"}.get(
                m.get("compliance",""), "⚪"
            )
            with st.expander(
                f"[{i}] {m.get('patient_id','?')} | {m.get('drg_group','?')} | "
                f"{m.get('section','?')} | {readmit_label} | {tier_label} {m.get('compliance','?').title()}"
            ):
                st.code(doc.page_content, language=None)
                st.caption(f"Admission: {m.get('admission_id','?')} | Note: {m.get('note_id','?')}")


# ── Tab 4: Patient Deep-Dive ──────────────────────────────────────────────────

def tab_patient_deep_dive(patients_df, admissions_df, labs_df, notes: dict,
                           features_df, artifacts, rag: ClinicalRAG):
    st.markdown("### Patient Deep-Dive")

    # Patient selector
    patient_ids = sorted(admissions_df["patient_id"].unique().tolist())
    selected_pid = st.selectbox("Select Patient ID", patient_ids,
                                help="Choose a patient to inspect their risk profile and clinical notes")

    pt_row   = patients_df[patients_df["patient_id"] == selected_pid].iloc[0]
    pt_adm   = admissions_df[admissions_df["patient_id"] == selected_pid].sort_values("admission_date")
    pt_labs  = labs_df[labs_df["patient_id"] == selected_pid]
    pt_feats = features_df[features_df["patient_id"] == selected_pid]

    if pt_adm.empty:
        st.warning("No admissions found for this patient.")
        return

    latest_adm = pt_adm.iloc[-1]
    latest_feat_rows = pt_feats[pt_feats["admission_id"] == latest_adm["admission_id"]]

    st.divider()
    col_a, col_b, col_c = st.columns([1, 1, 1])

    # ── Patient card ──
    with col_a:
        st.markdown("#### Patient Profile")
        st.markdown(f"""
| Field | Value |
|---|---|
| **Patient ID** | `{pt_row['patient_id']}` |
| **Age** | {pt_row['age']} |
| **Gender** | {pt_row.get('gender', 'N/A')} |
| **Race** | {pt_row.get('race', 'N/A')} |
| **Insurance** | {pt_row.get('insurance', 'N/A')} |
| **Charlson Index** | {pt_row.get('charlson_index', 'N/A')} |
| **# Diagnoses** | {pt_row.get('num_comorbidities', 'N/A')} |
| **Primary DRG** | {pt_row.get('primary_drg', 'N/A')} |
""")

    # ── Latest admission card ──
    with col_b:
        st.markdown("#### Latest Admission")
        readmit_badge = "🔴 Readmitted" if latest_adm["readmitted_30d"] == 1 else "🟢 Not Readmitted"
        st.markdown(f"""
| Field | Value |
|---|---|
| **DRG Group** | {latest_adm['drg_group']} |
| **Admission** | {latest_adm['admission_date']} |
| **Discharge** | {latest_adm['discharge_date']} |
| **LOS** | {latest_adm['los_days']} days |
| **Disposition** | {latest_adm['discharge_disposition']} |
| **Prior Admissions (12m)** | {latest_adm['prior_admissions_12m']} |
| **Outcome** | {readmit_badge} |
""")

    # ── Risk gauge ──
    with col_c:
        if not latest_feat_rows.empty:
            feat_row = latest_feat_rows.iloc[0]
            risk_res = predict_single(
                artifacts["model"], artifacts["feature_names"], feat_row
            )
            prob  = risk_res["probability"]
            tier  = risk_res["risk_tier"]
            color = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#22c55e"}[tier]

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"size": 28}},
                title={"text": f"Readmission Risk<br><b style='color:{color}'>{tier} Risk</b>"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": color},
                    "steps": [
                        {"range": [0, 15],  "color": "#dcfce7"},
                        {"range": [15, 30], "color": "#fef3c7"},
                        {"range": [30, 100],"color": "#fee2e2"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 3}, "value": prob * 100},
                },
            ))
            fig_gauge.update_layout(height=250, margin=dict(t=60,b=20,l=20,r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

    # ── Lab & clinical metrics ──
    latest_labs = pt_labs[pt_labs["admission_id"] == latest_adm["admission_id"]]
    if not latest_labs.empty:
        st.markdown("#### Clinical Complexity (Latest Admission)")
        v = latest_labs.iloc[0]
        col_v1, col_v2, col_v3, col_v4, col_v5 = st.columns(5)
        col_v1.metric("Lab Procedures",  int(v.get("num_lab_procedures", 0)))
        col_v2.metric("Medications",     int(v.get("num_medications", 0)),
                      delta="High burden" if v.get("num_medications", 0) > 15 else None,
                      delta_color="inverse")
        col_v3.metric("Diagnoses",       int(v.get("number_diagnoses", 0)))
        col_v4.metric("ER Visits (prior)",int(v.get("number_emergency", 0)))
        col_v5.metric("Meds Changed",    int(v.get("num_meds_changed", 0)))

    # ── SHAP waterfall ──
    if not latest_feat_rows.empty and len(latest_feat_rows) > 0:
        st.markdown("#### Risk Factor Breakdown (SHAP)")
        feat_row = latest_feat_rows.iloc[0]
        sw_df = shap_waterfall_data(artifacts["explainer"], artifacts["feature_names"], feat_row)
        st.plotly_chart(
            chart_shap_waterfall(sw_df, expected_value=0.18, prob=risk_res["probability"]),
            use_container_width=True,
        )

    # ── Clinical notes viewer ──
    st.markdown("#### Clinical Discharge Notes")
    adm_ids = pt_adm["admission_id"].tolist()
    note_ids = [f"N_{aid}" for aid in adm_ids if f"N_{aid}" in notes]

    if note_ids:
        note_select = st.selectbox(
            "Select Admission Note",
            note_ids,
            format_func=lambda nid: f"{nid} — {notes[nid]['drg_group']} ({notes[nid].get('mt_category', notes[nid].get('compliance', 'Note'))})"
        )
        with st.expander("View Full Discharge Summary", expanded=True):
            st.code(notes[note_select]["text"], language=None)
    else:
        st.info("No clinical notes found for this patient.")

    # ── RAG-augmented similar patient insights ──
    st.markdown("#### RAG-Augmented Insights — Similar Patient Patterns")
    st.caption(f"Retrieving readmission risk patterns from similar {latest_adm['drg_group']} patients...")
    with st.spinner("Searching clinical notes..."):
        similar_docs = rag.get_similar_patients(latest_adm["drg_group"], k=5)
    for doc in similar_docs:
        m = doc.metadata
        readmit_icon = "🔴" if m.get("readmitted") == "1" else "🟢"
        comp_icon = {"non-compliant":"🔴","partially compliant":"🟡","compliant":"🟢"}.get(
            m.get("compliance",""), "⚪"
        )
        with st.expander(
            f"{readmit_icon} {m.get('patient_id','?')} | {m.get('drg_group','?')} | "
            f"{m.get('section','?')} | {comp_icon} {m.get('compliance','?').title()}"
        ):
            st.write(doc.page_content[:600] + "...")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Header
    st.markdown("# 🏥 ClinicalPulse")
    st.markdown("**Patient Readmission Risk Intelligence Platform** — Powered by XGBoost + ChromaDB + LangChain")

    # Initialization with progress feedback
    with st.spinner("Initializing ClinicalPulse (first run may take 2-3 minutes)..."):
        patients_df, admissions_df, labs_df, notes, features_df = load_data()

    features_path = os.path.join(ROOT, "data", "processed", "features.csv")
    with st.spinner("Loading risk model..."):
        artifacts, features_scored, shap_imp, X_test, y_test, y_prob = load_model(features_path)

    with st.spinner("Loading RAG pipeline (downloads ~90MB embedding model on first run)..."):
        rag = load_rag()

    # Sidebar filters
    selected_drg, selected_year = sidebar(admissions_df, patients_df)
    filtered_adm = _filter(admissions_df, selected_drg, selected_year)
    sidebar_metrics(filtered_adm, patients_df)

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 EDA Dashboard",
        "🎯 Risk Model",
        "🔍 RAG Query",
        "👤 Patient Deep-Dive",
    ])

    with tab1:
        tab_eda(patients_df, admissions_df, labs_df, filtered_adm)

    with tab2:
        tab_risk_model(artifacts, features_scored, shap_imp, X_test, y_test, y_prob)

    with tab3:
        tab_rag_query(rag, admissions_df)

    with tab4:
        tab_patient_deep_dive(
            patients_df, admissions_df, labs_df, notes,
            features_scored, artifacts, rag
        )


if __name__ == "__main__":
    main()
