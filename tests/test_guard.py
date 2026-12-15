import os
import pandas as pd
import numpy as np
from drift_guard import audit_schema, compute_drift, find_error_slices, generate_html_report

def test_identical_data_is_green():
    df = pd.DataFrame({"x": np.random.normal(0, 1, 200), "cat": ["A", "B"] * 100})
    assert audit_schema(df, df)["status"] == "GREEN"
    drift = compute_drift(df, df)
    assert drift["x"]["status"] == "GREEN"
    assert drift["cat"]["status"] == "GREEN"

def test_shifted_data_is_red():
    base = pd.DataFrame({"x": np.random.normal(0, 1, 500)})
    curr = pd.DataFrame({"x": np.random.normal(5, 1, 500)})
    assert compute_drift(base, curr)["x"]["status"] == "RED"

def test_mixed_types_do_not_crash():
    base = pd.DataFrame({"code": [1, 2, 3] * 50})
    curr = pd.DataFrame({"code": ["1", "2", "99"] * 50})
    res = compute_drift(base, curr)
    assert res["code"]["status"] == "RED"

def test_slice_finder_catches_subgroup_spike():
    df = pd.DataFrame({
        "region": ["North"] * 100 + ["South"] * 100,
        "y_true": [0, 1] * 100,
        "y_pred": [0, 1] * 100
    })
    df.loc[df["region"] == "South", "y_pred"] = 1 - df.loc[df["region"] == "South", "y_true"]
    res = find_error_slices(df, target_col="y_true", pred_col="y_pred")
    assert res["enabled"] is True
    assert len(res["slices"]) > 0
    assert "region = South" in res["slices"][0]["slice"]

def test_html_report_generation(tmp_path):
    base = pd.DataFrame({"x": np.random.normal(0, 1, 100)})
    curr = pd.DataFrame({"x": np.random.normal(3, 1, 100)})
    schema = audit_schema(base, curr)
    drift = compute_drift(base, curr)
    slices = {"enabled": False, "slices": []}
    out_file = str(tmp_path / "test_report.html")
    overall = generate_html_report(base, curr, schema, drift, slices, out_file)
    assert overall == "RED"
    assert os.path.exists(out_file)
