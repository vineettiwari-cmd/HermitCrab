#!/usr/bin/env python3
import pandas as pd
from pathlib import Path

data = (
    Path.home()
    / "material_discovery_gnn/data/composition/oqmd_raw"
    / "OQMD_RAW_calculations.csv"
)

df = pd.read_csv(
    data,
    usecols=["id", "entry_id", "configuration", "label", "band_gap"],
)

print("Rows:", len(df))
print("Distinct entries:", df["entry_id"].nunique())

print("\nBand-gap statistics by label and configuration:")
summary = (
    df.groupby(["label", "configuration"], dropna=False)["band_gap"]
    .agg(
        records="size",
        missing="count",
        minimum="min",
        median="median",
        maximum="max",
    )
)
summary["missing"] = (
    df.groupby(["label", "configuration"], dropna=False)["band_gap"]
    .apply(lambda x: x.isna().sum())
)
print(summary.to_string())

print("\nCalculations per entry:")
counts = df.groupby("entry_id").size()
print(counts.describe())
print("Entries with multiple calculations:", (counts > 1).sum())
print("Maximum calculations for one entry:", counts.max())

print("\nNon-finite band-gap values:")
numeric = pd.to_numeric(df["band_gap"], errors="coerce")
print("Non-numeric/missing:", numeric.isna().sum())
print("Positive infinity:", (numeric == float("inf")).sum())
print("Negative infinity:", (numeric == float("-inf")).sum())
