import base64
import io
import matplotlib.pyplot as plt
import pandas as pd
from jinja2 import Template
from typing import Dict, Any

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Tabular Drift Guard — Audit Report</title>
<style>
  body { font-family: Arial, sans-serif; margin: 32px; background: #f8fafc; color: #1e293b; }
  .card { background: white; padding: 20px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 24px; }
  h1, h2 { color: #0f172a; }
  table { width: 100%; border-collapse: collapse; margin-top: 12px; }
  th, td { text-align: left; padding: 10px; border-bottom: 1px solid #e2e8f0; }
  th { background: #f1f5f9; }
  .badge { padding: 4px 10px; border-radius: 12px; font-weight: bold; font-size: 12px; color: white; }
  .GREEN { background: #16a34a; }
  .YELLOW { background: #d97706; }
  .RED { background: #dc2626; }
</style>
</head>
<body>
  <h1>Tabular Drift Guard — Pipeline Audit Report</h1>
  <div class="card">
    <h2>1. Executive Summary</h2>
    <p><strong>Overall Status:</strong> <span class="badge {{ overall_status }}">{{ overall_status }}</span></p>
    <p><strong>Rows Audited:</strong> Baseline = {{ schema.baseline_rows }} | Current = {{ schema.current_rows }}</p>
    <p><strong>Missing Columns:</strong> {{ schema.missing_columns or "None" }} | <strong>Null Spikes:</strong> {{ schema.null_spikes.keys()|list or "None" }}</p>
  </div>

  <div class="card">
    <h2>2. Feature Drift Analysis</h2>
    <table>
      <tr><th>Feature</th><th>Type</th><th>Drift Metric</th><th>P-Value / Notes</th><th>Status</th></tr>
      {% for col, info in drift.items() %}
      <tr>
        <td><strong>{{ col }}</strong></td>
        <td>{{ info.type }}</td>
        <td>{% if info.type == 'numeric' %}PSI = {{ info.psi }}{% else %}TVD = {{ info.tvd }}{% endif %}</td>
        <td>{% if info.type == 'numeric' %}p = {{ info.p_value }}{% else %}Unseen: {{ info.unseen_categories or "None" }}{% endif %}</td>
        <td><span class="badge {{ info.status }}">{{ info.status }}</span></td>
      </tr>
      {% endfor %}
    </table>
  </div>

  {% if slices.enabled %}
  <div class="card">
    <h2>3. Hidden Subgroup (Slice) Errors (Global Error: {{ slices.global_error_pct }}%)</h2>
    {% if slices.slices %}
    <table>
      <tr><th>Subgroup Filter</th><th>Rows</th><th>Slice Error</th><th>Gap vs Global</th><th>P-Value</th></tr>
      {% for s in slices.slices %}
      <tr>
        <td><strong>{{ s.slice }}</strong></td>
        <td>{{ s.sample_size }}</td>
        <td><span class="badge RED">{{ s.slice_error_pct }}%</span></td>
        <td>+{{ s.error_gap_pct }}%</td>
        <td>{{ s.p_value }}</td>
      </tr>
      {% endfor %}
    </table>
    {% else %}
    <p>No statistically significant slice error spikes detected.</p>
    {% endif %}
  </div>
  {% endif %}

  {% if chart_b64 %}
  <div class="card">
    <h2>4. Visual Distribution Shift (Top Drifted Feature)</h2>
    <img src="data:image/png;base64,{{ chart_b64 }}" style="max-width: 100%; height: auto;" />
  </div>
  {% endif %}
</body>
</html>
"""

def _plot_top_drift(baseline: pd.DataFrame, current: pd.DataFrame, drift: Dict[str, Any]) -> str:
    numeric_drifts = [(k, v["psi"]) for k, v in drift.items() if v["type"] == "numeric"]
    if not numeric_drifts:
        return ""
    top_col = max(numeric_drifts, key=lambda x: x[1])[0]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(baseline[top_col].dropna(), bins=25, alpha=0.5, density=True, label="Baseline", color="#2563eb")
    ax.hist(current[top_col].dropna(), bins=25, alpha=0.5, density=True, label="Current", color="#dc2626")
    ax.set_title(f"Distribution Comparison: {top_col}")
    ax.legend()

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def generate_html_report(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    schema: Dict[str, Any],
    drift: Dict[str, Any],
    slices: Dict[str, Any],
    output_path: str
) -> str:
    statuses = [schema["status"]] + [v["status"] for v in drift.values()]
    if slices.get("enabled") and len(slices.get("slices", [])) > 0:
        statuses.append("RED")

    overall = "RED" if "RED" in statuses else ("YELLOW" if "YELLOW" in statuses else "GREEN")
    chart_b64 = _plot_top_drift(baseline, current, drift)

    html = Template(HTML_TEMPLATE).render(
        overall_status=overall,
        schema=schema,
        drift=drift,
        slices=slices,
        chart_b64=chart_b64
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return overall
