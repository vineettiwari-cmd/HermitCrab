#!/usr/bin/env python3
import pandas as pd
from pathlib import Path

DATA = (
    Path.home()
    / "material_discovery_gnn/data/composition/oqmd_raw"
)

entries = pd.read_csv(
    DATA / "OQMD_RAW_entries.csv",
    usecols=["id", "composition_id", "delta_e", "stability"],
)

calculations = pd.read_csv(
    DATA / "OQMD_RAW_calculations.csv",
    usecols=["id", "entry_id", "band_gap"],
)

formation = pd.read_csv(
    DATA / "OQMD_RAW_formation_energies.csv",
    usecols=["id", "entry_id", "calculation_id", "stability", "delta_e"],
)

print("ROWS")
print("entries:", len(entries))
print("calculations:", len(calculations))
print("formation energies:", len(formation))

print("\nID UNIQUENESS")
print("entries unique IDs:", entries["id"].is_unique)
print("calculations unique IDs:", calculations["id"].is_unique)
print("formation unique IDs:", formation["id"].is_unique)

entry_ids = set(entries["id"].dropna().astype("int64"))
calc_ids = set(calculations["id"].dropna().astype("int64"))

print("\nFOREIGN-KEY COVERAGE")
print(
    "calculations.entry_id unmatched:",
    (~calculations["entry_id"].isin(entry_ids)).sum(),
)
print(
    "formation.entry_id unmatched:",
    (~formation["entry_id"].isin(entry_ids)).sum(),
)
print(
    "formation.calculation_id unmatched:",
    (~formation["calculation_id"].isin(calc_ids)).sum(),
)

print("\nMISSINGNESS")
for name, df, columns in [
    ("entries", entries, ["composition_id", "delta_e", "stability"]),
    ("calculations", calculations, ["entry_id", "band_gap"]),
    ("formation", formation, ["entry_id", "calculation_id", "stability", "delta_e"]),
]:
    print(f"\n{name}")
    print(df[columns].isna().sum())

print("\nBAND GAP DISTRIBUTION")
print(calculations["band_gap"].describe())
print("exact zero gaps:", (calculations["band_gap"] == 0).sum())
print("missing gaps:", calculations["band_gap"].isna().sum())
