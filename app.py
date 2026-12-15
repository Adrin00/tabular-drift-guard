import os
import pandas as pd
import streamlit as st
from drift_guard import audit_schema, compute_drift, find_error_slices, generate_html_report

st.set_page_config(page_title="Tabular Drift Guard", layout="wide")

st.title("Tabular Drift Guard")
st.markdown("**Automated Data Drift & Slice-Error Auditor for Analytics & ML Pipelines**")

mode = st.radio(
    "Choose how you want to test:",
    ["Run Built-in Demo Dataset (Instant Test)", "Upload Your Own CSV Files"],
    horizontal=True
)

base_df, curr_df = None, None
target_col, pred_col = None, None

if mode == "Run Built-in Demo Dataset (Instant Test)":
    if not os.path.exists("examples/baseline.csv"):
        os.system("python examples/generate_demo_data.py")
    base_df = pd.read_csv("examples/baseline.csv")
    curr_df = pd.read_csv("examples/current.csv")
    target_col = "actual_churn"
    pred_col = "predicted_churn"
    st.info("Loaded built-in telecom dataset (1,000 rows) with injected age drift, missing values, and a hidden subgroup failure.")
else:
    col1, col2 = st.columns(2)
    with col1:
        base_file = st.file_uploader("1. Upload Baseline (Historical) CSV", type=["csv"])
    with col2:
        curr_file = st.file_uploader("2. Upload Current (New) CSV", type=["csv"])

    if base_file and curr_file:
        try:
            base_df = pd.read_csv(base_file)
            curr_df = pd.read_csv(curr_file)
            if base_df.empty or curr_df.empty:
                st.error("One or both uploaded CSV files contain 0 rows of data. Please upload non-empty files.")
                base_df, curr_df = None, None
        except pd.errors.EmptyDataError:
            st.error("One of the uploaded files is completely blank. Please upload valid CSV files.")
            base_df, curr_df = None, None

    if base_df is not None and curr_df is not None:
        all_cols = ["None"] + list(curr_df.columns)
        c1, c2 = st.columns(2)
        with c1:
            t_choice = st.selectbox("Ground-Truth Target Column (Optional)", all_cols)
        with c2:
            p_choice = st.selectbox("Model Prediction Column (Optional)", all_cols)
        target_col = None if t_choice == "None" else t_choice
        pred_col = None if p_choice == "None" else p_choice

if base_df is not None and curr_df is not None:
    if st.button("Run Pipeline Audit", type="primary"):
        with st.spinner("Auditing schema, statistical drift, and subgroup slices..."):
            exclude = [c for c in [target_col, pred_col] if c]
            schema_res = audit_schema(base_df, curr_df)
            drift_res = compute_drift(base_df, curr_df, exclude_cols=exclude)

            if target_col and pred_col:
                slice_res = find_error_slices(curr_df, target_col=target_col, pred_col=pred_col)
            else:
                slice_res = {"enabled": False, "slices": []}

            report_path = "audit_report.html"
            overall = generate_html_report(base_df, curr_df, schema_res, drift_res, slice_res, report_path)

            if overall == "RED":
                st.error(f"Audit Complete — Overall Status: {overall} (Critical Drift or Slice Failure Detected)")
            elif overall == "YELLOW":
                st.warning(f"Audit Complete — Overall Status: {overall} (Moderate Warnings Detected)")
            else:
                st.success(f"Audit Complete — Overall Status: {overall} (All Checks Passed)")

            with open(report_path, "r", encoding="utf-8") as f:
                html_content = f.read()

            st.download_button(
                label="Download Full HTML Audit Report",
                data=html_content,
                file_name="audit_report.html",
                mime="text/html"
            )

            st.components.v1.html(html_content, height=900, scrolling=True)
