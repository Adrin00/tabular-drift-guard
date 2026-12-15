import itertools
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportions_ztest
from typing import List, Dict, Any

def find_error_slices(
    df: pd.DataFrame,
    target_col: str,
    pred_col: str,
    min_slice_size: int = 30,
    error_margin: float = 0.10
) -> Dict[str, Any]:
    if df.empty or target_col not in df.columns or pred_col not in df.columns:
        return {"enabled": False, "reason": "Empty data or target/prediction column not found.", "slices": []}

    work_df = df.dropna(subset=[target_col, pred_col]).copy()
    if work_df.empty:
        return {"enabled": False, "reason": "No valid rows after dropping missing target/prediction values.", "slices": []}

    # Auto-detect Regression (continuous numbers like prices) vs Classification (labels like 0/1)
    is_regression = (
        pd.api.types.is_numeric_dtype(work_df[target_col])
        and pd.api.types.is_numeric_dtype(work_df[pred_col])
        and work_df[target_col].nunique() > 20
    )

    if is_regression:
        abs_errors = (work_df[target_col] - work_df[pred_col]).abs()
        # Flag rows where prediction error falls in the worst 20% (80th percentile) of the dataset
        severe_cutoff = float(np.percentile(abs_errors, 80))
        work_df["_is_error"] = (abs_errors > severe_cutoff).astype(int)
        task_mode = "regression (high-error tail)"
    else:
        work_df["_is_error"] = (work_df[target_col] != work_df[pred_col]).astype(int)
        task_mode = "classification"

    global_error = float(work_df["_is_error"].mean())
    total_n = len(work_df)
    total_errors = int(work_df["_is_error"].sum())

    feature_cols = [c for c in df.columns if c not in [target_col, pred_col]]
    binned_cols = []

    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(work_df[col]):
            try:
                work_df[col] = pd.qcut(work_df[col], q=3, labels=["Low", "Medium", "High"], duplicates="drop").astype(str)
                binned_cols.append(col)
            except Exception:
                continue
        elif work_df[col].nunique() <= 15:
            work_df[col] = work_df[col].fillna("MISSING").astype(str)
            binned_cols.append(col)

    flagged_slices: List[Dict[str, Any]] = []

    for depth in [1, 2]:
        for col_combo in itertools.combinations(binned_cols, depth):
            grouped = work_df.groupby(list(col_combo))["_is_error"].agg(["count", "sum", "mean"]).reset_index()
            for _, row in grouped.iterrows():
                count = int(row["count"])
                errors = int(row["sum"])
                slice_err = float(row["mean"])

                if count < min_slice_size or (slice_err - global_error) < error_margin:
                    continue

                try:
                    _, p_val = proportions_ztest([errors, total_errors], [count, total_n], alternative="larger")
                except Exception:
                    p_val = 1.0

                if p_val < 0.05:
                    condition = " AND ".join([f"{c} = {row[c]}" for c in col_combo])
                    flagged_slices.append({
                        "slice": condition,
                        "sample_size": count,
                        "slice_error_pct": round(slice_err * 100, 2),
                        "global_error_pct": round(global_error * 100, 2),
                        "error_gap_pct": round((slice_err - global_error) * 100, 2),
                        "p_value": round(float(p_val), 4)
                    })

    flagged_slices.sort(key=lambda x: x["error_gap_pct"], reverse=True)

    return {
        "enabled": True,
        "task_mode": task_mode,
        "global_error_pct": round(global_error * 100, 2),
        "slices": flagged_slices[:10]
    }
