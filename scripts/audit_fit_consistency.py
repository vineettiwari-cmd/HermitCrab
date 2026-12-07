
import pandas as pd
from pathlib import Path

D = (
    Path.home()
    / "material_discovery_gnn/data/composition/oqmd_raw"
)

fe = pd.read_csv(
    D / "OQMD_RAW_formation_energies.csv",
    usecols=[
        "id", "entry_id", "calculation_id",
        "fit_id", "delta_e", "stability",
    ],
)

print("Records per entry and fit:")
fit_counts = pd.crosstab(fe["entry_id"], fe["fit_id"])
print(fit_counts.value_counts().head(20).to_string())

print("\nNumber of fit types per entry:")
n_fits = fe.groupby("entry_id")["fit_id"].nunique(dropna=True)
print(n_fits.value_counts().sort_index().to_string())

print("\nEntries with multiple records in the same fit:")
per_fit = fe.groupby(["entry_id", "fit_id"], dropna=False).size()
print("Entry-fit groups with >1 record:", (per_fit > 1).sum())
print("Maximum records per entry-fit:", per_fit.max())

print("\nStandard-fit records:")
standard = fe[fe["fit_id"] == "standard"]
print("Rows:", len(standard))
print("Distinct entries:", standard["entry_id"].nunique())
print("Duplicate entry IDs:", standard["entry_id"].duplicated().sum())
print("Missing stability:", standard["stability"].isna().sum())

