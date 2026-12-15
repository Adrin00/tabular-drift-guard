import sys
import pandas as pd
import typer
from drift_guard.schema import audit_schema
from drift_guard.drift import compute_drift
from drift_guard.slicer import find_error_slices
from drift_guard.reporter import generate_html_report

app = typer.Typer(help="Tabular Drift Guard — Automated Data Drift & Slice-Error Auditor")

@app.callback()
def main():
    """
    Tabular Drift Guard CLI.
    """
    pass

@app.command()
def audit(
    baseline: str = typer.Option(..., help="Path to baseline CSV file"),
    current: str = typer.Option(..., help="Path to current CSV file"),
    target: str = typer.Option(None, help="Ground-truth target column name (optional)"),
    pred: str = typer.Option(None, help="Model prediction column name (optional)"),
    out: str = typer.Option("audit_report.html", help="Output HTML report path"),
    strict: bool = typer.Option(False, help="Exit with code 1 if RED issues are detected")
):
    try:
        base_df = pd.read_csv(baseline)
        curr_df = pd.read_csv(current)
    except pd.errors.EmptyDataError:
        typer.echo("Error: One of the input CSV files is completely empty.", err=True)
        sys.exit(1)

    if base_df.empty or curr_df.empty:
        typer.echo("Error: One or both CSV files contain 0 rows of data.", err=True)
        sys.exit(1)

    exclude = [c for c in [target, pred] if c]
    schema_res = audit_schema(base_df, curr_df)
    drift_res = compute_drift(base_df, curr_df, exclude_cols=exclude)

    if target and pred:
        slice_res = find_error_slices(curr_df, target_col=target, pred_col=pred)
    else:
        slice_res = {"enabled": False, "slices": []}

    overall = generate_html_report(base_df, curr_df, schema_res, drift_res, slice_res, out)
    typer.echo(f"Audit complete! Overall Status: {overall} | Report saved to: {out}")

    if strict and overall == "RED":
        sys.exit(1)

if __name__ == "__main__":
    app()

