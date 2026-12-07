
#!/usr/bin/env python3

"""
Build comprehensive, UNFILTERED OQMD raw datasets.

Inputs (preserved unchanged):
    data/composition/oqmd_raw/OQMD_RAW_entries.csv
    data/composition/oqmd_raw/OQMD_RAW_calculations.csv
    data/composition/oqmd_raw/OQMD_RAW_formation_energies.csv

Outputs:
    data/composition/oqmd_raw_all/OQMD_RAW_ALL_CALCULATIONS.csv
    data/composition/oqmd_raw_all/OQMD_RAW_ALL_FORMATION_ENERGIES.csv
    data/composition/oqmd_raw_all/OQMD_RAW_ALL_MANIFEST.txt

No property filtering, deduplication, clipping, or selection
of preferred calculations is performed.
"""

from pathlib import Path
import pandas as pd
import json
import sys

ROOT = Path.home() / "material_discovery_gnn"

INPUT_DIR = ROOT / "data" / "composition" / "oqmd_raw"
OUTPUT_DIR = ROOT / "data" / "composition" / "oqmd_raw_all"

ENTRIES_FILE = INPUT_DIR / "OQMD_RAW_entries.csv"
CALCULATIONS_FILE = INPUT_DIR / "OQMD_RAW_calculations.csv"
FORMATION_FILE = INPUT_DIR / "OQMD_RAW_formation_energies.csv"

CALC_OUTPUT = OUTPUT_DIR / "OQMD_RAW_ALL_CALCULATIONS.csv"
FORM_OUTPUT = OUTPUT_DIR / "OQMD_RAW_ALL_FORMATION_ENERGIES.csv"
MANIFEST_OUTPUT = OUTPUT_DIR / "OQMD_RAW_ALL_MANIFEST.txt"

CHUNK_SIZE = 100_000


def require_columns(df, required, filename):
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {sorted(missing)}"
        )


def prefixed_columns(df, prefix, exceptions=None):
    """Rename columns to prevent collisions while preserving all fields."""
    exceptions = exceptions or {}
    return df.rename(
        columns={
            col: exceptions.get(col, f"{prefix}{col}")
            for col in df.columns
        }
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in (ENTRIES_FILE, CALCULATIONS_FILE, FORMATION_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")

    print("Reading OQMD entry metadata...")
    entries = pd.read_csv(ENTRIES_FILE, low_memory=False)

    require_columns(
        entries,
        ["id", "path", "label", "composition_id"],
        ENTRIES_FILE.name,
    )

    if entries["id"].duplicated().any():
        raise ValueError("Entry table has duplicate IDs; investigate before joining.")

    entry_meta = prefixed_columns(
        entries,
        "entry_",
        exceptions={"id": "entry_meta_id"},
    )

    print(f"Entry rows: {len(entries):,}")
    print("Building complete calculation table...")

    # Write every calculation, including calculations without
    # a formation-energy record. Preserve every original field.
    calc_rows = 0
    calc_unmatched_entries = 0
    first_chunk = True

    for chunk in pd.read_csv(
        CALCULATIONS_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        require_columns(
            chunk,
            ["id", "entry_id", "band_gap"],
            CALCULATIONS_FILE.name,
        )

        calc_rows += len(chunk)

        merged = chunk.merge(
            entry_meta,
            how="left",
            left_on="entry_id",
            right_on="entry_meta_id",
            validate="many_to_one",
            indicator="_entry_join",
        )

        calc_unmatched_entries += int(
            (merged["_entry_join"] == "left_only").sum()
        )
        merged.drop(columns=["_entry_join"], inplace=True)

        merged.to_csv(
            CALC_OUTPUT,
            index=False,
            mode="w" if first_chunk else "a",
            header=first_chunk,
        )
        first_chunk = False

        print(f"\rCalculations processed: {calc_rows:,}", end="", flush=True)

    print("\nCalculation table complete.")

    # Read all calculation fields to attach the exact calculation
    # associated with each formation-energy record.
    print("Reading calculation lookup for formation-energy records...")

    calc = pd.read_csv(CALCULATIONS_FILE, low_memory=False)

    require_columns(
        calc,
        ["id", "entry_id"],
        CALCULATIONS_FILE.name,
    )

    if calc["id"].duplicated().any():
        raise ValueError(
            "Calculation IDs are not unique; refusing an ambiguous join."
        )

    calc_meta = prefixed_columns(
        calc,
        "calc_",
        exceptions={
            "id": "calc_id",
            "entry_id": "calc_entry_id",
        },
    )

    # Keep all formation-energy rows, including repeated entry IDs,
    # different fit types, and rows with missing calculation matches.
    print("Building complete formation-energy table...")

    formation_rows = 0
    unmatched_calculations = 0
    unmatched_entries = 0
    entry_mismatches = 0
    first_chunk = True

    for chunk in pd.read_csv(
        FORMATION_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    ):
        require_columns(
            chunk,
            ["id", "entry_id", "calculation_id", "fit_id",
             "delta_e", "stability"],
            FORMATION_FILE.name,
        )

        formation_rows += len(chunk)

        # Join using the exact calculation ID, not just the formula
        # or entry ID.
        merged = chunk.merge(
            calc_meta,
            how="left",
            left_on="calculation_id",
            right_on="calc_id",
            validate="many_to_one",
            indicator="_calc_join",
        )

        unmatched_calculations += int(
            (merged["_calc_join"] == "left_only").sum()
        )
        merged.drop(columns=["_calc_join"], inplace=True)

        # Keep a diagnostic flag for inconsistent entry/calculation links.
        merged["calc_entry_matches_fe_entry"] = (
            merged["calc_entry_id"].isna()
            | merged["entry_id"].eq(merged["calc_entry_id"])
        )

        entry_mismatches += int(
            (
                merged["calc_entry_id"].notna()
                & ~merged["entry_id"].eq(merged["calc_entry_id"])
            ).sum()
        )

        # Add the complete entry metadata without dropping unmatched rows.
        merged = merged.merge(
            entry_meta,
            how="left",
            left_on="entry_id",
            right_on="entry_meta_id",
            validate="many_to_one",
            indicator="_entry_join",
        )

        unmatched_entries += int(
            (merged["_entry_join"] == "left_only").sum()
        )
        merged.drop(columns=["_entry_join"], inplace=True)

        merged.to_csv(
            FORM_OUTPUT,
            index=False,
            mode="w" if first_chunk else "a",
            header=first_chunk,
        )
        first_chunk = False

        print(
            f"\rFormation-energy records processed: {formation_rows:,}",
            end="",
            flush=True,
        )

    print("\nFormation-energy table complete.")

    # Record counts, joins, and output locations for reproducibility.
    with open(MANIFEST_OUTPUT, "w", encoding="utf-8") as f:
        f.write("OQMD UNFILTERED RAW DATASET BUILD\n")
        f.write("=" * 50 + "\n\n")

        f.write("Input files (originals not modified):\n")
        f.write(f"  {ENTRIES_FILE}\n")
        f.write(f"  {CALCULATIONS_FILE}\n")
        f.write(f"  {FORMATION_FILE}\n\n")

        f.write("Input row counts:\n")
        f.write(f"  Entries: {len(entries):,}\n")
        f.write(f"  Calculations: {calc_rows:,}\n")
        f.write(f"  Formation-energy records: {formation_rows:,}\n\n")

        f.write("Join diagnostics:\n")
        f.write(
            "  Calculations without matching entry metadata: "
            f"{calc_unmatched_entries:,}\n"
        )
        f.write(
            "  Formation records without matching calculation: "
            f"{unmatched_calculations:,}\n"
        )
        f.write(
            "  Formation records without matching entry metadata: "
            f"{unmatched_entries:,}\n"
        )
        f.write(
            "  Formation/calculation entry-ID mismatches: "
            f"{entry_mismatches:,}\n\n"
        )

        f.write("Output files:\n")
        f.write(f"  {CALC_OUTPUT}\n")
        f.write(f"  {FORM_OUTPUT}\n\n")

        f.write("Processing policy:\n")
        f.write("  No formula-based deduplication\n")
        f.write("  No filtering by band-gap fidelity or calculation label\n")
        f.write("  No filtering of missing properties\n")
        f.write("  No clipping or removal of negative values\n")
        f.write("  No preferred calculation selected\n")
        f.write("  Original raw tables remain unchanged\n")

    print("\nBUILD COMPLETE")
    print(f"Calculations:       {calc_rows:,}")
    print(f"Formation records:  {formation_rows:,}")
    print(f"Unmatched calc IDs: {unmatched_calculations:,}")
    print(f"Entry ID mismatches:{entry_mismatches:,}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Manifest: {MANIFEST_OUTPUT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise

