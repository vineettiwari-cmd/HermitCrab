import pandas as pd
from pathlib import Path

BASE_DIR = Path(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/")

INPUT_FILES = {
    "TIER_1": BASE_DIR / "data/composition/FINAL_TIER1_LOW.csv",
    "TIER_2": BASE_DIR / "data/composition/FINAL_TIER2_MID.csv",
    "TIER_3": BASE_DIR / "data/composition/FINAL_TIER3_HIGH.csv",
}

OUTPUT_FILE = BASE_DIR / "data/composition/UNIFIED_STUDENT_DATASET.csv"

print("=" * 100)
print("STEP 0: BUILDING UNIFIED MULTI-FIDELITY STUDENT DATASET")
print("=" * 100)

dataframes = []

for expected_tier, file_path in INPUT_FILES.items():

    print("\n" + "=" * 100)
    print(f"LOADING {expected_tier}")
    print("=" * 100)
    print(f"Input: {file_path}")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required input file not found:\n{file_path}"
        )

    df = pd.read_csv(
        file_path,
        low_memory=False
    )

    print(f"Rows loaded: {len(df):,}")
    print(f"Columns loaded: {len(df.columns)}")

    required_columns = [
        "formula",
        "bandgap_value",
        "fidelity"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{expected_tier} is missing required columns: "
            f"{missing_columns}"
        )

    # Preserve the original fidelity column exactly as supplied.
    df["fidelity"] = df["fidelity"].astype(str).str.strip()

    print("\nOriginal fidelity values:")
    print(
        df["fidelity"]
        .value_counts(dropna=False)
        .to_string()
    )

    # Add one standardized modelling tier column.
    # The file itself defines the intended tier.
    df["tier"] = expected_tier

    # Preserve explicit provenance of which frozen input file
    # this row originated from.
    df["student_source_tier_file"] = expected_tier

    print("\nStandardized tier assigned:")
    print(
        df["tier"]
        .value_counts(dropna=False)
        .to_string()
    )

    print(
        f"\nMissing formula values: "
        f"{df['formula'].isna().sum():,}"
    )

    print(
        f"Missing bandgap values: "
        f"{df['bandgap_value'].isna().sum():,}"
    )

    print(
        f"Unique formulas (raw representation): "
        f"{df['formula'].nunique(dropna=True):,}"
    )

    numeric_bandgap = pd.to_numeric(
        df["bandgap_value"],
        errors="coerce"
    )

    print(
        f"Bandgap range: "
        f"{numeric_bandgap.min():.6f} to "
        f"{numeric_bandgap.max():.6f} eV"
    )

    dataframes.append(df)


print("\n" + "=" * 100)
print("CHECKING COLUMN CONSISTENCY")
print("=" * 100)

reference_columns = list(dataframes[0].columns)

for i, df in enumerate(dataframes):

    tier_name = list(INPUT_FILES.keys())[i]

    current_columns = list(df.columns)

    missing_from_current = [
        column
        for column in reference_columns
        if column not in current_columns
    ]

    extra_in_current = [
        column
        for column in current_columns
        if column not in reference_columns
    ]

    if missing_from_current or extra_in_current:

        print(f"\nColumn differences detected in {tier_name}")

        if missing_from_current:
            print(
                "Missing relative to first dataset:"
            )
            print(missing_from_current)

        if extra_in_current:
            print(
                "Additional columns:"
            )
            print(extra_in_current)

    else:
        print(
            f"{tier_name}: column structure matches reference"
        )


print("\n" + "=" * 100)
print("BUILDING UNION OF ALL COLUMNS")
print("=" * 100)

all_columns = []

for df in dataframes:

    for column in df.columns:

        if column not in all_columns:

            all_columns.append(column)

print(
    f"Total columns in unified schema: "
    f"{len(all_columns):,}"
)


print("\n" + "=" * 100)
print("ALIGNING DATASET SCHEMAS")
print("=" * 100)

aligned_dataframes = []

for expected_tier, df in zip(
    INPUT_FILES.keys(),
    dataframes
):

    aligned_df = df.copy()

    for column in all_columns:

        if column not in aligned_df.columns:

            aligned_df[column] = pd.NA

    aligned_df = aligned_df[all_columns]

    print(
        f"{expected_tier}: "
        f"{len(aligned_df):,} rows | "
        f"{len(aligned_df.columns):,} columns"
    )

    aligned_dataframes.append(
        aligned_df
    )


print("\n" + "=" * 100)
print("MERGING TIER 1 + TIER 2 + TIER 3")
print("=" * 100)

unified_df = pd.concat(
    aligned_dataframes,
    axis=0,
    ignore_index=True
)


print("\n" + "=" * 100)
print("FINAL UNIFIED STUDENT DATASET VALIDATION")
print("=" * 100)

expected_total = sum(
    len(df)
    for df in dataframes
)

if len(unified_df) != expected_total:

    raise RuntimeError(
        f"Row count mismatch.\n"
        f"Expected: {expected_total:,}\n"
        f"Actual: {len(unified_df):,}"
    )


expected_tiers = {
    "TIER_1",
    "TIER_2",
    "TIER_3"
}

observed_tiers = set(
    unified_df["tier"]
    .dropna()
    .unique()
)

if observed_tiers != expected_tiers:

    raise RuntimeError(
        f"Unexpected final tier values.\n"
        f"Expected: {sorted(expected_tiers)}\n"
        f"Observed: {sorted(observed_tiers)}"
    )


print(
    f"\nTotal rows: "
    f"{len(unified_df):,}"
)

print(
    f"Total columns: "
    f"{len(unified_df.columns):,}"
)


print("\nTIER DISTRIBUTION:")

print(
    unified_df["tier"]
    .value_counts()
    .sort_index()
    .to_string()
)


print("\nFIDELITY DISTRIBUTION:")

print(
    unified_df["fidelity"]
    .value_counts(dropna=False)
    .to_string()
)


print(
    f"\nMissing formulas: "
    f"{unified_df['formula'].isna().sum():,}"
)

print(
    f"Missing bandgap values: "
    f"{unified_df['bandgap_value'].isna().sum():,}"
)

print(
    f"Unique raw formulas: "
    f"{unified_df['formula'].nunique(dropna=True):,}"
)


numeric_bandgap = pd.to_numeric(
    unified_df["bandgap_value"],
    errors="coerce"
)

print(
    f"Overall bandgap range: "
    f"{numeric_bandgap.min():.6f} to "
    f"{numeric_bandgap.max():.6f} eV"
)


print("\nDUPLICATE AUDIT:")

exact_duplicates = unified_df.duplicated().sum()

print(
    f"Exact duplicate complete rows: "
    f"{exact_duplicates:,}"
)


duplicate_key_columns = [
    "formula",
    "tier",
    "bandgap_value"
]

duplicate_key_rows = (
    unified_df
    .duplicated(
        subset=duplicate_key_columns,
        keep=False
    )
    .sum()
)

print(
    f"Rows sharing formula + tier + bandgap_value: "
    f"{duplicate_key_rows:,}"
)


print("\n" + "=" * 100)
print("WRITING UNIFIED STUDENT DATASET")
print("=" * 100)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

unified_df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\nOUTPUT:")

print(OUTPUT_FILE)


print(
    f"\nRows written: "
    f"{len(unified_df):,}"
)

print(
    f"Columns written: "
    f"{len(unified_df.columns):,}"
)


print("\n" + "=" * 100)
print("UNIFIED STUDENT DATASET COMPLETE")
print("=" * 100)
