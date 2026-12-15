import pandas as pd
from typing import Dict, Any

def audit_schema(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    null_threshold: float = 0.05
) -> Dict[str, Any]:
    if baseline.empty or current.empty:
        return {
            "status": "RED",
            "baseline_rows": len(baseline),
            "current_rows": len(current),
            "missing_columns": [],
            "extra_columns": [],
            "dtype_mismatches": {},
            "null_spikes": {},
            "error": "One or both datasets are empty."
        }

    base_cols = set(baseline.columns)
    curr_cols = set(current.columns)

    missing_columns = sorted(list(base_cols - curr_cols))
    extra_columns = sorted(list(curr_cols - base_cols))
    common_columns = sorted(list(base_cols.intersection(curr_cols)))

    dtype_mismatches = {}
    null_spikes = {}

    for col in common_columns:
        base_dtype = str(baseline[col].dtype)
        curr_dtype = str(current[col].dtype)
        if base_dtype != curr_dtype:
            dtype_mismatches[col] = {"baseline": base_dtype, "current": curr_dtype}

        base_null = float(baseline[col].isna().mean())
        curr_null = float(current[col].isna().mean())
        diff = curr_null - base_null

        if diff > null_threshold:
            null_spikes[col] = {
                "baseline_null_pct": round(base_null * 100, 2),
                "current_null_pct": round(curr_null * 100, 2),
                "increase_pct": round(diff * 100, 2),
            }

    has_critical_issue = len(missing_columns) > 0 or len(dtype_mismatches) > 0

    return {
        "status": "RED" if has_critical_issue else ("YELLOW" if null_spikes else "GREEN"),
        "baseline_rows": len(baseline),
        "current_rows": len(current),
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "dtype_mismatches": dtype_mismatches,
        "null_spikes": null_spikes,
    }
