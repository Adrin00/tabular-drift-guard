import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any, List, Optional

def calculate_psi(baseline: pd.Series, current: pd.Series, bins: int = 10) -> float:
    base_clean = baseline.dropna().values
    curr_clean = current.dropna().values

    if len(base_clean) == 0 or len(curr_clean) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(base_clean, quantiles))

    if len(bin_edges) < 3:
        return 0.0

    base_counts, _ = np.histogram(base_clean, bins=bin_edges)
    curr_counts, _ = np.histogram(curr_clean, bins=bin_edges)

    base_pct = np.clip(base_counts / len(base_clean), 1e-6, None)
    curr_pct = np.clip(curr_counts / len(curr_clean), 1e-6, None)

    psi = np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct))
    return float(round(psi, 4))

def compute_drift(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    exclude_cols: Optional[List[str]] = None
) -> Dict[str, Any]:
    exclude = set(exclude_cols or [])
    common_cols = sorted(list(set(baseline.columns).intersection(set(current.columns)) - exclude))
    results = {}

    for col in common_cols:
        if pd.api.types.is_numeric_dtype(baseline[col]) and pd.api.types.is_numeric_dtype(current[col]):
            # Skip numeric ID columns where almost every row is unique
            if baseline[col].nunique() / max(len(baseline), 1) > 0.95 and pd.api.types.is_integer_dtype(baseline[col]):
                continue

            psi = calculate_psi(baseline[col], current[col])
            base_clean = baseline[col].dropna()
            curr_clean = current[col].dropna()

            if len(base_clean) > 0 and len(curr_clean) > 0:
                ks_stat, p_val = stats.ks_2samp(base_clean, curr_clean)
            else:
                ks_stat, p_val = 0.0, 1.0

            status = "RED" if psi >= 0.25 else ("YELLOW" if psi >= 0.10 else "GREEN")
            results[col] = {
                "type": "numeric",
                "psi": psi,
                "ks_stat": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 4),
                "status": status,
            }
        else:
            # Auto-skip text IDs, timestamps, or free-text columns (>90% unique values)
            if baseline[col].nunique() / max(len(baseline), 1) > 0.90:
                continue

            base_str = baseline[col].fillna("MISSING").astype(str)
            curr_str = current[col].fillna("MISSING").astype(str)

            base_dist = base_str.value_counts(normalize=True)
            curr_dist = curr_str.value_counts(normalize=True)

            all_cats = sorted(list(set(base_dist.index).union(set(curr_dist.index))))
            base_probs = np.array([base_dist.get(c, 0.0) for c in all_cats])
            curr_probs = np.array([curr_dist.get(c, 0.0) for c in all_cats])

            tvd = float(round(0.5 * np.sum(np.abs(base_probs - curr_probs)), 4))
            unseen_cats = [c for c in curr_dist.index if c not in base_dist.index]

            status = "RED" if tvd >= 0.25 or len(unseen_cats) > 0 else ("YELLOW" if tvd >= 0.10 else "GREEN")
            results[col] = {
                "type": "categorical",
                "tvd": tvd,
                "unseen_categories": unseen_cats,
                "status": status,
            }

    return results

