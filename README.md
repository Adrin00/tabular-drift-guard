# Tabular Drift Guard
[![CI Tests](https://github.com/Adrin00/tabular-drift-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/Adrin00/tabular-drift-guard/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/github/1497596386.svg)](https://doi.org/10.5281/zenodo.25237668)

**Automated Data Drift & Slice-Error Auditor for Analytics and ML Pipelines**

`tabular-drift-guard` is a lightweight Python library, CLI tool, and Streamlit web app that audits incoming tabular datasets against historical baselines—detecting schema regressions, statistical feature drift (PSI, KS-Test, Total Variation Distance), and statistically significant subgroup (slice) prediction errors. It only takes CSV format.

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/Adrin00/tabular-drift-guard.git
```

## Usage

### 1. In Python Code
```python
import pandas as pd
from drift_guard import audit_schema, compute_drift, find_error_slices, generate_html_report

base_df = pd.read_csv("baseline.csv")
curr_df = pd.read_csv("current.csv")

schema_res = audit_schema(base_df, curr_df)
drift_res = compute_drift(base_df, curr_df, exclude_cols=["actual_churn", "predicted_churn"])
slice_res = find_error_slices(curr_df, target_col="actual_churn", pred_col="predicted_churn")

generate_html_report(base_df, curr_df, schema_res, drift_res, slice_res, "audit_report.html")
```

### 2. From the Command Line (CLI)
```bash
drift-guard audit --baseline baseline.csv --current current.csv --target actual_churn --pred predicted_churn --out audit_report.html
```

### 3. Interactive Web Dashboard
```bash
git clone https://github.com/Adrin00/tabular-drift-guard.git
cd tabular-drift-guard
pip install -r requirements.txt
streamlit run app.py
```
