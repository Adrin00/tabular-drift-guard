import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

baseline = pd.DataFrame({
    "age": np.random.normal(38, 10, n).round(0),
    "monthly_bill": np.random.normal(65, 15, n).round(2),
    "city": np.random.choice(["Dhaka", "Chittagong", "Sylhet"], n, p=[0.6, 0.25, 0.15]),
    "payment_method": np.random.choice(["Card", "MobileBanking", "Cash"], n),
    "actual_churn": np.random.choice([0, 1], n, p=[0.8, 0.2])
})
baseline["predicted_churn"] = baseline["actual_churn"]

current = pd.DataFrame({
    "age": np.random.normal(49, 12, n).round(0),
    "monthly_bill": np.random.normal(66, 15, n).round(2),
    "city": np.random.choice(["Dhaka", "Chittagong", "Sylhet"], n, p=[0.6, 0.25, 0.15]),
    "payment_method": np.random.choice(["Card", "MobileBanking", "Cash"], n),
    "actual_churn": np.random.choice([0, 1], n, p=[0.8, 0.2])
})
current.loc[np.random.choice(n, 100, replace=False), "monthly_bill"] = np.nan

current["predicted_churn"] = current["actual_churn"]
flip_idx = np.random.choice(n, 80, replace=False)
current.loc[flip_idx, "predicted_churn"] = 1 - current.loc[flip_idx, "predicted_churn"]

mask = (current["city"] == "Dhaka") & (current["payment_method"] == "MobileBanking")
current.loc[mask, "predicted_churn"] = 1 - current.loc[mask, "actual_churn"]

baseline.to_csv("examples/baseline.csv", index=False)
current.to_csv("examples/current.csv", index=False)
print("Saved examples/baseline.csv and examples/current.csv!")
