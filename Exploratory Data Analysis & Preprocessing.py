import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Load Data
df = pd.read_csv("indian_wooden_handicrafts_export.csv")
df["export_date"] = pd.to_datetime(df["export_date"])

# 1. Feature Engineering
df["year"] = df["export_date"].dt.year
df["month"] = df["export_date"].dt.month
df["unit_price_usd"] = df["declared_value_usd"] / df["quantity"]

# 2. EDA Metrics
print("--- Export Intelligence Summary ---")
print(
    "Total Export Volume (USD):",
    f"${df['declared_value_usd'].sum():,.2f}",
)
print("Top Export Hub:", df.groupby("craft_hub")["declared_value_usd"].sum().idxmax())
print(
    "Top Destination Country:",
    df.groupby("destination_country")["declared_value_usd"].sum().idxmax(),
)

# 3. Aggregation for Analysis
hub_summary = (
    df.groupby(["craft_hub", "wood_type"])["declared_value_usd"]
    .agg(["sum", "mean", "count"])
    .reset_index()
)
print("\nHub & Wood Breakdown (Top 5):")
print(hub_summary.head())