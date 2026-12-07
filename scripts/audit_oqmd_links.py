import pandas as pd
from pathlib import Path

D = Path.home() / "material_discovery_gnn/data/composition/oqmd_raw"

calc = pd.read_csv(
    D / "OQMD_RAW_calculations.csv",
    usecols=["id", "entry_id", "label", "configuration", "band_gap"],
)

fe = pd.read_csv(
    D / "OQMD_RAW_formation_energies.csv",
    usecols=["id", "entry_id", "calculation_id", "fit_id", "delta_e", "stability"],
)


linked = fe.merge(
    calc[["id", "entry_id", "label", "configuration", "band_gap"]],
    left_on="calculation_id",
    right_on="id",
    how="left",
    suffixes=("_fe", "_calc"),
    validate="many_to_one",
    indicator=True,
)

print("Formation-energy records:", len(fe))
print("Linked records:", (linked["_merge"] == "both").sum())
print("Unlinked records:", (linked["_merge"] == "left_only").sum())
print("Records with missing band gap:", linked["band_gap"].isna().sum())

print("\nFormation-energy records by fit:")
print(fe["fit_id"].value_counts(dropna=False).to_string())

print("\nCalculation labels among linked records:")
print(linked["label"].value_counts(dropna=False).head(30).to_string())

print("\nConfigurations among linked records:")
print(linked["configuration"].value_counts(dropna=False).to_string())

print("\nBand-gap statistics for linked records:")
print(linked["band_gap"].describe())
print("Negative values:", (linked["band_gap"] < 0).sum())
print("Zero values:", (linked["band_gap"] == 0).sum())
