#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
import sys

ROOT = Path.home() / "material_discovery_gnn"
RAW = ROOT / "data/composition/oqmd_raw"
OUT = ROOT / "data/composition/OQMD_RAW_COMPLETE.csv"
CHUNK = 25000

ENTRIES = RAW / "OQMD_RAW_entries.csv"
CALCS = RAW / "OQMD_RAW_calculations.csv"
FORMATION = RAW / "OQMD_RAW_formation_energies.csv"

BASE = [
    "record_id", "source", "source_id", "record_type",
    "entry_id", "calculation_id", "fit_id",
    "formula", "formula_norm",
    "bandgap_value", "bandgap_fidelity",
    "formation_energy", "e_above_hull",
    "exfoliation_energy", "electron_effective_mass",
    "hole_effective_mass",
    "calculation_label", "calculation_configuration",
]

ENTRY_RENAME = {
    "id": "entry_meta_id",
    "composition_id": "entry_formula",
}

CALC_RENAME = {
    "id": "calc_id",
    "entry_id": "calc_entry_id",
    "composition_id": "calc_formula",
}

FE_RENAME = {
    "id": "fe_id",
    "entry_id": "fe_entry_id",
    "calculation_id": "fe_calculation_id",
}


def prefixed_columns(columns, prefix, special):
    return [special.get(c, prefix + c) for c in columns]


def prefixed_frame(df, prefix, special):
    return df.rename(columns={
        c: special.get(c, prefix + c) for c in df.columns
    })


def check_inputs():
    for p in (ENTRIES, CALCS, FORMATION):
        if not p.is_file():
            raise FileNotFoundError(f"Missing input: {p}")


def main():
    check_inputs()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    print("Loading entry-to-formula mapping...", flush=True)

    # Formula is entries.composition_id, confirmed by the SQL foreign key.
    entries = pd.read_csv(ENTRIES, low_memory=False)
    entries = prefixed_frame(entries, "entry_", ENTRY_RENAME)

    if entries["entry_meta_id"].duplicated().any():
        raise ValueError("Duplicate entry IDs. Stopping to avoid ambiguous joins.")

    # Discover source columns without loading either large table.
    calc_headers = pd.read_csv(CALCS, nrows=0).columns.tolist()
    fe_headers = pd.read_csv(FORMATION, nrows=0).columns.tolist()

    calc_out_cols = prefixed_columns(calc_headers, "calc_", CALC_RENAME)
    fe_out_cols = prefixed_columns(fe_headers, "fe_", FE_RENAME)
    entry_out_cols = entries.columns.tolist()

    columns = list(dict.fromkeys(
        BASE + entry_out_cols + calc_out_cols + fe_out_cols
    ))

    if OUT.exists():
        OUT.unlink()

    first = True
    calc_count = 0
    fe_count = 0
    missing_calc_entry = 0
    missing_fe_entry = 0

    # PASS 1: Every calculation, including those with missing band gaps.
    print("PASS 1: Writing calculation records...", flush=True)

    for chunk in pd.read_csv(CALCS, chunksize=CHUNK, low_memory=False):
        calc_count += len(chunk)
        chunk = prefixed_frame(chunk, "calc_", CALC_RENAME)

        df = chunk.merge(
            entries,
            how="left",
            left_on="calc_entry_id",
            right_on="entry_meta_id",
            validate="many_to_one",
            indicator="_join",
        )

        missing_calc_entry += int((df["_join"] == "left_only").sum())
        df.drop(columns="_join", inplace=True)

        df["source"] = "OQMD"
        df["record_type"] = "calculation"
        df["source_id"] = df["calc_id"].astype("string")
        df["record_id"] = "OQMD:calculation:" + df["source_id"]

        df["entry_id"] = df["calc_entry_id"]
        df["calculation_id"] = df["calc_id"]
        df["fit_id"] = pd.NA

        df["formula"] = df["entry_formula"].fillna(df["calc_formula"])
        df["formula_norm"] = (
            df["formula"].astype("string").str.replace(r"\s+", "", regex=True)
        )

        df["bandgap_value"] = pd.to_numeric(df["calc_band_gap"], errors="coerce")
        df["bandgap_fidelity"] = pd.NA
        df["formation_energy"] = pd.NA
        df["e_above_hull"] = pd.NA
        df["exfoliation_energy"] = pd.NA
        df["electron_effective_mass"] = pd.NA
        df["hole_effective_mass"] = pd.NA
        df["calculation_label"] = df.get("calc_label", pd.NA)
        df["calculation_configuration"] = df.get("calc_configuration", pd.NA)

        df.reindex(columns=columns).to_csv(
            OUT, index=False, mode="w" if first else "a",
            header=first, na_rep=""
        )
        first = False
        print(f"\rCalculation records: {calc_count:,}", end="", flush=True)

    print("\nCalculation pass complete.", flush=True)

    # PASS 2: Every formation-energy record, independently preserved.
    print("PASS 2: Writing formation-energy records...", flush=True)

    for chunk in pd.read_csv(FORMATION, chunksize=CHUNK, low_memory=False):
        fe_count += len(chunk)
        chunk = prefixed_frame(chunk, "fe_", FE_RENAME)

        df = chunk.merge(
            entries,
            how="left",
            left_on="fe_entry_id",
            right_on="entry_meta_id",
            validate="many_to_one",
            indicator="_join",
        )

        missing_fe_entry += int((df["_join"] == "left_only").sum())
        df.drop(columns="_join", inplace=True)

        df["source"] = "OQMD"
        df["record_type"] = "formation_energy"
        df["source_id"] = df["fe_id"].astype("string")
        df["record_id"] = "OQMD:formation:" + df["source_id"]

        df["entry_id"] = df["fe_entry_id"]
        df["calculation_id"] = df["fe_calculation_id"]
        df["fit_id"] = df.get("fe_fit_id", pd.NA)

        df["formula"] = df["entry_formula"]
        df["formula_norm"] = (
            df["formula"].astype("string").str.replace(r"\s+", "", regex=True)
        )

        # No calculation is joined here: the exact calculation_id is
        # retained for later linking, avoiding an expensive many-to-many join.
        df["bandgap_value"] = pd.NA
        df["bandgap_fidelity"] = pd.NA
        df["formation_energy"] = pd.to_numeric(
            df["fe_delta_e"], errors="coerce"
        )
        df["e_above_hull"] = pd.to_numeric(
            df["fe_stability"], errors="coerce"
        )
        df["exfoliation_energy"] = pd.NA
        df["electron_effective_mass"] = pd.NA
        df["hole_effective_mass"] = pd.NA
        df["calculation_label"] = pd.NA
        df["calculation_configuration"] = pd.NA

        df.reindex(columns=columns).to_csv(
            OUT, index=False, mode="a", header=False, na_rep=""
        )
        print(f"\rFormation-energy records: {fe_count:,}", end="", flush=True)

    print("\n\nBUILD COMPLETE", flush=True)
    print(f"Calculation records: {calc_count:,}")
    print(f"Formation-energy records: {fe_count:,}")
    print(f"Total output rows: {calc_count + fe_count:,}")
    print(f"Calculations without entry metadata: {missing_calc_entry:,}")
    print(f"Formation records without entry metadata: {missing_fe_entry:,}")
    print(f"Output: {OUT}")
    print(f"Columns: {len(columns)}")

    manifest = OUT.with_suffix(".manifest.txt")
    with manifest.open("w", encoding="utf-8") as f:
        f.write("OQMD RAW COMPLETE\n")
        f.write(f"Calculation records: {calc_count}\n")
        f.write(f"Formation-energy records: {fe_count}\n")
        f.write(f"Total output rows: {calc_count + fe_count}\n")
        f.write(f"Calculations without entry metadata: {missing_calc_entry}\n")
        f.write(f"Formation records without entry metadata: {missing_fe_entry}\n")
        f.write(f"Columns: {len(columns)}\n")
        f.write("All calculation and formation records retained separately.\n")
        f.write("No formula-based deduplication or property filtering performed.\n")
        f.write("Band-gap fidelity remains unassigned pending audit.\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr, flush=True)
        raise
