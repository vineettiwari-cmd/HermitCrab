#!/usr/bin/env python3

import os
import pandas as pd
import numpy as np

# =============================================================================
# BANDGAP_Ev PROVENANCE AUDIT
#
# READ-ONLY SCRIPT
#
# Determines, for every row in CANON_TEACHER.csv:
#
#   Which source-specific bandgap column(s) match bandgap_eV?
#
# A row may have:
#   - exactly one matching source
#   - multiple matching sources
#   - no matching source
#
# NO FILES ARE CREATED.
# NO FILES ARE MODIFIED.
# TERMINAL OUTPUT ONLY.
# =============================================================================


BASE_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/"
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")

INPUT_FILE = os.path.join(
    PROCESSED_DIR,
    "canon_TEACHER.csv"
)

# Numerical comparison tolerance.
#
# rtol=1e-8 means relative floating-point differences are tolerated.
# atol=1e-8 handles tiny absolute floating-point differences.
RTOL = 1e-8
ATOL = 1e-8


print("=" * 100)
print("BANDGAP_Ev PROVENANCE AUDIT")
print("=" * 100)

print("\nINPUT FILE:")
print(INPUT_FILE)

print("\nTHIS SCRIPT IS READ-ONLY.")
print("NO FILES WILL BE CREATED.")
print("NO FILES WILL BE MODIFIED.")

print("\n" + "=" * 100)
print("1. LOADING TEACHER DATASET")
print("=" * 100)

df = pd.read_csv(
    INPUT_FILE,
    low_memory=False
)

print(f"\nRows loaded:    {len(df):,}")
print(f"Columns loaded: {len(df.columns):,}")


# =============================================================================
# 2. VERIFY PRIMARY TARGET
# =============================================================================

print("\n" + "=" * 100)
print("2. VERIFYING PRIMARY TARGET: bandgap_eV")
print("=" * 100)

if "bandgap_eV" not in df.columns:
    raise ValueError(
        "ERROR: bandgap_eV column does not exist in CANON_TEACHER.csv"
    )

target = pd.to_numeric(
    df["bandgap_eV"],
    errors="coerce"
)

valid_target_mask = target.notna()

print(f"\nValid numeric bandgap_eV values: {valid_target_mask.sum():,}")
print(f"Missing/unusable bandgap_eV values: {(~valid_target_mask).sum():,}")

if valid_target_mask.sum() == 0:
    raise ValueError(
        "No valid bandgap_eV values found."
    )


# =============================================================================
# 3. DEFINE BANDGAP SOURCE COLUMNS
# =============================================================================

print("\n" + "=" * 100)
print("3. IDENTIFYING SOURCE-SPECIFIC BANDGAP COLUMNS")
print("=" * 100)


# Explicitly known candidate target columns.
#
# We intentionally exclude:
#   - CBM
#   - VBM
#   - Fermi energy
#   - lattice constants
#   - decomposition energies
#
# because these are NOT bandgap targets.

PREFERRED_BANDGAP_COLUMNS = [

    # Materials Project
    "mp_bandgap_eV",

    # JARVIS
    "jarvis_optb88_bandgap_eV",
    "jarvis_mbj_bandgap_eV",
    "jarvis_hse_bandgap_eV",

    # C2DB
    "c2db_dft_bandgap_eV",
    "c2db_dft_direct_bandgap_eV",
    "c2db_dft_direct_bandgap_nosoc_eV",

    "c2db_hse_bandgap_eV",
    "c2db_hse_direct_bandgap_eV",

    "c2db_gw_bandgap_eV",
    "c2db_gw_direct_bandgap_eV",

    # Other explicit gap columns
    "Band_gap_HSE",
    "Band_gap_GGA",

    "PBE_gap",
    "HSE_gap",

    # Half-metal-specific gap values
    "halfmetal_gap_hse",
    "halfmetal_gap_dir_hse",

    # Existing canonical target
    "bandgap_value"
]


available_columns = [
    col
    for col in PREFERRED_BANDGAP_COLUMNS
    if col in df.columns
]


missing_columns = [
    col
    for col in PREFERRED_BANDGAP_COLUMNS
    if col not in df.columns
]


print("\nAVAILABLE BANDGAP SOURCE COLUMNS:")

for i, col in enumerate(available_columns, start=1):

    non_null = df[col].notna().sum()

    print(
        f"  {i:2d}. "
        f"{col:<45} "
        f"non-null={non_null:,}"
    )


if missing_columns:

    print("\nEXPECTED COLUMNS NOT PRESENT:")

    for col in missing_columns:
        print(f"  - {col}")


print(
    f"\nTotal available source-specific bandgap columns: "
    f"{len(available_columns)}"
)


if len(available_columns) == 0:
    raise ValueError(
        "No source-specific bandgap columns available for provenance analysis."
    )


# =============================================================================
# 4. BUILD MATCH MATRIX
# =============================================================================

print("\n" + "=" * 100)
print("4. COMPARING bandgap_eV AGAINST EVERY SOURCE COLUMN")
print("=" * 100)

print(
    f"\nComparison tolerance:"
    f"\n  rtol = {RTOL}"
    f"\n  atol = {ATOL}"
)


match_matrix = pd.DataFrame(
    False,
    index=df.index,
    columns=available_columns
)


for i, col in enumerate(available_columns, start=1):

    source = pd.to_numeric(
        df[col],
        errors="coerce"
    )

    valid_source = source.notna()

    comparison_mask = (
        valid_target_mask
        &
        valid_source
    )

    matches = np.zeros(
        len(df),
        dtype=bool
    )

    matches[comparison_mask] = np.isclose(
        target.loc[comparison_mask].to_numpy(),
        source.loc[comparison_mask].to_numpy(),
        rtol=RTOL,
        atol=ATOL,
        equal_nan=False
    )

    match_matrix[col] = matches

    print(
        f"  [{i:2d}/{len(available_columns):2d}] "
        f"{col:<45} "
        f"matches={matches.sum():,}"
    )


# =============================================================================
# 5. COUNT MATCHES PER ROW
# =============================================================================

print("\n" + "=" * 100)
print("5. ROW-LEVEL PROVENANCE CLASSIFICATION")
print("=" * 100)


match_count = match_matrix.sum(
    axis=1
)


zero_match = (
    match_count == 0
)

single_match = (
    match_count == 1
)

multiple_match = (
    match_count > 1
)


print(f"\nRows with ZERO matching source columns:     {zero_match.sum():,}")
print(f"Rows with EXACTLY ONE matching source:      {single_match.sum():,}")
print(f"Rows with MULTIPLE matching source columns: {multiple_match.sum():,}")

print(
    f"\nTotal rows classified: "
    f"{len(df):,}"
)


# =============================================================================
# 6. DISTRIBUTION OF NUMBER OF MATCHES
# =============================================================================

print("\n" + "=" * 100)
print("6. NUMBER OF MATCHING SOURCE COLUMNS PER ROW")
print("=" * 100)


distribution = (
    match_count
    .value_counts()
    .sort_index()
)


for n_matches, count in distribution.items():

    pct = (
        count / len(df)
    ) * 100

    if n_matches == 0:
        label = "UNEXPLAINED"

    elif n_matches == 1:
        label = "UNIQUE PROVENANCE"

    else:
        label = "MULTIPLE POSSIBLE PROVENANCES"

    print(
        f"{n_matches:2d} matching column(s): "
        f"{count:>8,} "
        f"({pct:7.3f}%) "
        f"--> {label}"
    )


# =============================================================================
# 7. EXACTLY ONE MATCH: ASSIGN UNIQUE PROVENANCE
# =============================================================================

print("\n" + "=" * 100)
print("7. UNIQUE PROVENANCE ASSIGNMENT")
print("=" * 100)


unique_provenance = {}


for col in available_columns:

    count = (
        single_match
        &
        match_matrix[col]
    ).sum()

    unique_provenance[col] = int(count)


print("\nROWS WITH EXACTLY ONE IDENTIFIABLE SOURCE:\n")


unique_sorted = sorted(
    unique_provenance.items(),
    key=lambda x: x[1],
    reverse=True
)


for col, count in unique_sorted:

    if count > 0:

        pct = (
            count / len(df)
        ) * 100

        print(
            f"{col:<45} "
            f"{count:>8,} "
            f"({pct:7.3f}% of all rows)"
        )


# =============================================================================
# 8. MULTIPLE-MATCH COMBINATIONS
# =============================================================================

print("\n" + "=" * 100)
print("8. MULTIPLE-PROVENANCE COMBINATIONS")
print("=" * 100)


if multiple_match.sum() == 0:

    print(
        "\nNo rows have multiple matching source columns."
    )

else:

    def get_match_signature(row):

        cols = row.index[
            row.to_numpy()
        ]

        return " | ".join(cols)


    multi_signatures = (
        match_matrix.loc[multiple_match]
        .apply(
            get_match_signature,
            axis=1
        )
    )


    signature_counts = (
        multi_signatures
        .value_counts()
    )


    print(
        f"\nTotal multiple-match rows: "
        f"{multiple_match.sum():,}"
    )

    print(
        "\nMost common provenance combinations:\n"
    )


    for signature, count in signature_counts.head(50).items():

        pct = (
            count / len(df)
        ) * 100

        print(
            f"{count:>8,} "
            f"({pct:7.3f}%)"
        )

        print(
            f"    {signature}"
        )


# =============================================================================
# 9. PER-COLUMN MATCH CONTRIBUTION
# =============================================================================

print("\n" + "=" * 100)
print("9. TOTAL MATCH CONTRIBUTION BY SOURCE COLUMN")
print("=" * 100)


column_match_counts = (
    match_matrix
    .sum()
    .sort_values(
        ascending=False
    )
)


for col, count in column_match_counts.items():

    pct = (
        count / len(df)
    ) * 100

    print(
        f"{col:<45} "
        f"{count:>8,} "
        f"({pct:7.3f}% of all rows)"
    )


# =============================================================================
# 10. UNEXPLAINED ROWS
# =============================================================================

print("\n" + "=" * 100)
print("10. UNEXPLAINED bandgap_eV VALUES")
print("=" * 100)


unexplained_count = zero_match.sum()


print(
    f"\nRows where bandgap_eV matches NONE "
    f"of the source-specific gap columns: "
    f"{unexplained_count:,}"
)


if unexplained_count > 0:

    print(
        "\nFirst 20 unexplained rows:"
    )


    # Useful metadata columns if present.
    metadata_candidates = [

        "composition_group_id",
        "formula",
        "reduced_formula",
        "material_id",
        "jid",
        "mp_id",

        "bandgap_eV",
        "bandgap_value",

        "tier",
        "fidelity",
        "fidelity_level",
        "source",
        "database"
    ]


    display_cols = [

        col
        for col in metadata_candidates
        if col in df.columns
    ]


    unexplained_preview = df.loc[
        zero_match,
        display_cols
    ].head(20)


    print(
        unexplained_preview.to_string(
            index=False
        )
    )


# =============================================================================
# 11. FIDELITY / TIER METADATA DISCOVERY
# =============================================================================

print("\n" + "=" * 100)
print("11. FIDELITY / TIER / SOURCE METADATA DISCOVERY")
print("=" * 100)


metadata_keywords = [

    "tier",
    "fidelity",
    "source",
    "database",
    "method",
    "functional",
    "level"
]


metadata_columns = []


for col in df.columns:

    lower_col = col.lower()

    if any(
        keyword in lower_col
        for keyword in metadata_keywords
    ):

        metadata_columns.append(
            col
        )


if len(metadata_columns) == 0:

    print(
        "\nNo obvious fidelity/tier/source metadata columns found."
    )

else:

    print(
        "\nPotential metadata columns found:"
    )


    for col in metadata_columns:

        nunique = (
            df[col]
            .nunique(
                dropna=True
            )
        )

        print(
            f"\nCOLUMN: {col}"
        )

        print(
            f"  Non-null values: "
            f"{df[col].notna().sum():,}"
        )

        print(
            f"  Unique values: "
            f"{nunique:,}"
        )


        if nunique <= 30:

            counts = (
                df[col]
                .value_counts(
                    dropna=False
                )
            )

            print(
                "  Distribution:"
            )


            for value, count in counts.items():

                print(
                    f"    {str(value):<30} "
                    f"{count:,}"
                )


# =============================================================================
# 12. CROSS-TAB: UNIQUE PROVENANCE VS TIER/FIDELITY
# =============================================================================

print("\n" + "=" * 100)
print("12. PROVENANCE VS FIDELITY / TIER")
print("=" * 100)


# Build a provenance label.
provenance_label = pd.Series(
    "UNEXPLAINED",
    index=df.index,
    dtype="object"
)


# Unique matches.
for col in available_columns:

    mask = (
        single_match
        &
        match_matrix[col]
    )

    provenance_label.loc[mask] = col


# Multiple matches.
provenance_label.loc[
    multiple_match
] = "MULTIPLE_MATCHES"


# Identify likely tier/fidelity columns.
preferred_metadata = [

    "tier",
    "fidelity",
    "fidelity_level",
    "fidelity_tier",
    "source",
    "database"
]


for meta_col in preferred_metadata:

    if meta_col not in df.columns:
        continue


    print(
        f"\nCROSS-TAB: provenance vs {meta_col}"
    )


    crosstab = pd.crosstab(
        provenance_label,
        df[meta_col],
        dropna=False
    )


    print(
        crosstab.to_string()
    )


# =============================================================================
# 13. NEGATIVE BANDGAP AUDIT
# =============================================================================

print("\n" + "=" * 100)
print("13. NEGATIVE bandgap_eV AUDIT")
print("=" * 100)


negative_target = (
    target < 0
)


negative_count = (
    negative_target.sum()
)


print(
    f"\nNegative bandgap_eV rows: "
    f"{negative_count:,}"
)


if negative_count > 0:

    print(
        "\nNegative values:"
    )


    negative_indices = (
        np.where(
            negative_target.to_numpy()
        )[0]
    )


    for idx in negative_indices[:20]:

        row_matches = [

            col
            for col in available_columns
            if match_matrix.iloc[idx][col]
        ]


        print(
            f"\nRow index: {idx}"
        )

        print(
            f"bandgap_eV: {target.iloc[idx]}"
        )

        print(
            f"Matching provenance columns: "
            f"{row_matches if row_matches else 'NONE'}"
        )


# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 100)
print("FINAL PROVENANCE AUDIT SUMMARY")
print("=" * 100)


print(
    f"\nTotal teacher rows: "
    f"{len(df):,}"
)

print(
    f"Valid bandgap_eV rows: "
    f"{valid_target_mask.sum():,}"
)

print(
    f"\nUNIQUE PROVENANCE: "
    f"{single_match.sum():,}"
)

print(
    f"MULTIPLE MATCHING SOURCES: "
    f"{multiple_match.sum():,}"
)

print(
    f"UNEXPLAINED: "
    f"{zero_match.sum():,}"
)


print(
    "\n" + "=" * 100
)

print(
    "READ-ONLY AUDIT COMPLETE"
)

print(
    "NO FILES WERE CREATED."
)

print(
    "NO FILES WERE MODIFIED."
)

print(
    "=" * 100
)
