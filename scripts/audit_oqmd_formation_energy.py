
import pandas as pd
from pathlib import Path

D = (
    Path.home()
    / "material_discovery_gnn/data/composition/oqmd_raw"
)

fe = pd.read_csv(
    D / "OQMD_RAW_formation_energies.csv",
    usecols=[
        "id", "composition_id", "entry_id", "calculation_id",
        "fit_id", "stability", "delta_e",
    ],
)

print("Total formation-energy records:", len(fe))
print("\nRecords by fit_id:")
print(fe["fit_id"].value_counts(dropna=False).to_string())

print("\nRecords per entry_id:")
per_entry = fe.groupby("entry_id").size()
print(per_entry.describe().to_string())
print("Entries with multiple formation-energy records:",
      (per_entry > 1).sum())
print("Maximum records per entry:", per_entry.max())

print("\nMissing values:")
print(fe[["stability", "delta_e"]].isna().sum().to_string())

print("\nStability distribution:")
print(fe["stability"].describe().to_string())
print("Negative stability:", (fe["stability"] < 0).sum())
print("Zero stability:", (fe["stability"] == 0).sum())

print("\nFormation-energy distribution:")
print(fe["delta_e"].describe().to_string())
print("Negative formation energy:", (fe["delta_e"] < 0).sum())
print("Zero formation energy:", (fe["delta_e"] == 0).sum())

