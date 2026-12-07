# audit_canonicalization_merging.py

import pandas as pd
from pymatgen.core import Composition
from collections import defaultdict

TEACHER_FILE = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/data/processed/canon_TEACHER.csv"
STUDENT_FILE = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/data/processed/canon_STUDENT.csv"

print("=" * 100)
print("CANONICALIZATION + ELEMENT UNIVERSE AUDIT")
print("=" * 100)


def get_elements(formula):
    try:
        comp = Composition(str(formula))
        return [str(el) for el in comp.elements]
    except Exception:
        return []


def audit_dataset(name, path):

    print("\n" + "=" * 100)
    print(f"PROCESSING {name}")
    print("=" * 100)

    df = pd.read_csv(path, low_memory=False)

    print(f"Rows loaded: {len(df):,}")
    print(f"Columns loaded: {len(df.columns):,}")

    if "formula" not in df.columns:
        raise ValueError(f"{name}: formula column not found")

    if "composition_group_id" not in df.columns:
        raise ValueError(
            f"{name}: composition_group_id column not found"
        )

    # --------------------------------------------------
    # RAW FORMULA STATISTICS
    # --------------------------------------------------

    raw_formula_count = df["formula"].nunique(dropna=True)

    canonical_count = df[
        "composition_group_id"
    ].nunique(dropna=True)

    raw_formula_collapses = (
        raw_formula_count - canonical_count
    )

    print("\nFORMULA STATISTICS")
    print(f"Unique raw formulas: {raw_formula_count:,}")
    print(f"Unique canonical compositions: {canonical_count:,}")
    print(
        f"Raw formula identities merged: "
        f"{raw_formula_collapses:,}"
    )

    # --------------------------------------------------
    # ELEMENT UNIVERSE
    # --------------------------------------------------

    print("\nEXTRACTING ELEMENT UNIVERSE...")

    element_set = set()

    for formula in df["formula"].dropna().astype(str):
        element_set.update(get_elements(formula))

    element_list = sorted(element_set)

    print("\nELEMENT STATISTICS")
    print(
        f"Unique chemical elements present: "
        f"{len(element_list)}"
    )

    print("\nELEMENTS:")
    print(", ".join(element_list))

    # --------------------------------------------------
    # CANONICALIZATION GROUP ANALYSIS
    # --------------------------------------------------

    print("\nANALYZING FORMULA MERGING...")

    group_stats = (
        df.groupby("composition_group_id")["formula"]
        .agg(
            raw_formula_count="nunique",
            row_count="size"
        )
        .reset_index()
    )

    merged_groups = group_stats[
        group_stats["raw_formula_count"] > 1
    ]

    print(
        f"Canonical compositions with multiple raw "
        f"formula representations: {len(merged_groups):,}"
    )

    # --------------------------------------------------
    # ROWS AFFECTED BY MERGING
    # --------------------------------------------------

    merged_group_ids = set(
        merged_groups["composition_group_id"]
    )

    rows_in_merged_groups = df[
        df["composition_group_id"].isin(
            merged_group_ids
        )
    ]

    print(
        f"Rows belonging to merged canonical groups: "
        f"{len(rows_in_merged_groups):,}"
    )

    # --------------------------------------------------
    # FORMULA REPRESENTATION DIFFERENCES
    # --------------------------------------------------

    formula_changed = (
        df["formula"].astype(str)
        !=
        df["composition_group_id"].astype(str)
    )

    print(
        f"Rows whose raw formula differs from canonical "
        f"formula: {formula_changed.sum():,}"
    )

    # --------------------------------------------------
    # TOP MERGED COMPOSITION GROUPS
    # --------------------------------------------------

    print("\nTOP 20 LARGEST CANONICAL MERGING GROUPS")

    top_groups = (
        group_stats
        .sort_values(
            ["raw_formula_count", "row_count"],
            ascending=False
        )
        .head(20)
    )

    for _, row in top_groups.iterrows():

        canonical = row["composition_group_id"]

        raw_forms = sorted(
            df.loc[
                df["composition_group_id"] == canonical,
                "formula"
            ]
            .dropna()
            .astype(str)
            .unique()
        )

        print("\nCanonical composition:")
        print(f"  {canonical}")

        print(
            f"  Unique raw representations: "
            f"{row['raw_formula_count']}"
        )

        print(
            f"  Total dataset rows: "
            f"{row['row_count']}"
        )

        print(
            "  Raw formulas:"
        )

        print(
            "    " +
            " | ".join(raw_forms[:20])
        )

    # --------------------------------------------------
    # EXPLICIT EXAMPLES
    # --------------------------------------------------

    print("\nSAMPLE CANONICALIZATION MERGES")

    sample_groups = (
        merged_groups
        .sort_values(
            "raw_formula_count",
            ascending=False
        )
        .head(25)
    )

    for _, row in sample_groups.iterrows():

        canonical = row["composition_group_id"]

        raw_forms = sorted(
            df.loc[
                df["composition_group_id"] == canonical,
                "formula"
            ]
            .dropna()
            .astype(str)
            .unique()
        )

        print(
            f"{' | '.join(raw_forms[:10])} "
            f"--> {canonical}"
        )

    return {
        "name": name,
        "rows": len(df),
        "raw_formula_count": raw_formula_count,
        "canonical_count": canonical_count,
        "raw_formula_collapses": raw_formula_collapses,
        "elements": element_set,
        "merged_groups": len(merged_groups),
        "rows_in_merged_groups": len(
            rows_in_merged_groups
        ),
        "formula_changed_rows": formula_changed.sum()
    }


teacher_results = audit_dataset(
    "CANON_TEACHER",
    TEACHER_FILE
)

student_results = audit_dataset(
    "CANON_STUDENT",
    STUDENT_FILE
)


# ======================================================
# CROSS-DATASET ELEMENT COMPARISON
# ======================================================

teacher_elements = teacher_results["elements"]
student_elements = student_results["elements"]

shared_elements = (
    teacher_elements
    &
    student_elements
)

teacher_only = (
    teacher_elements
    -
    student_elements
)

student_only = (
    student_elements
    -
    teacher_elements
)

global_elements = (
    teacher_elements
    |
    student_elements
)


print("\n" + "=" * 100)
print("TEACHER vs STUDENT ELEMENT UNIVERSE")
print("=" * 100)

print(
    f"\nTeacher unique elements: "
    f"{len(teacher_elements)}"
)

print(
    f"Student unique elements: "
    f"{len(student_elements)}"
)

print(
    f"Shared elements: "
    f"{len(shared_elements)}"
)

print(
    f"Teacher-only elements: "
    f"{len(teacher_only)}"
)

print(
    f"Student-only elements: "
    f"{len(student_only)}"
)

print(
    f"Global element universe: "
    f"{len(global_elements)}"
)


print("\nSHARED ELEMENTS:")
print(
    ", ".join(
        sorted(shared_elements)
    )
)


print("\nTEACHER-ONLY ELEMENTS:")

if teacher_only:
    print(
        ", ".join(
            sorted(teacher_only)
        )
    )
else:
    print("None")


print("\nSTUDENT-ONLY ELEMENTS:")

if student_only:
    print(
        ", ".join(
            sorted(student_only)
        )
    )
else:
    print("None")


# ======================================================
# FINAL SUMMARY
# ======================================================

print("\n" + "=" * 100)
print("FINAL CANONICALIZATION SUMMARY")
print("=" * 100)

print(
    f"\nTEACHER"
)

print(
    f"  Rows: "
    f"{teacher_results['rows']:,}"
)

print(
    f"  Raw formulas: "
    f"{teacher_results['raw_formula_count']:,}"
)

print(
    f"  Canonical compositions: "
    f"{teacher_results['canonical_count']:,}"
)

print(
    f"  Raw formula identities merged: "
    f"{teacher_results['raw_formula_collapses']:,}"
)

print(
    f"  Canonical groups containing multiple "
    f"formula representations: "
    f"{teacher_results['merged_groups']:,}"
)

print(
    f"  Rows in merged groups: "
    f"{teacher_results['rows_in_merged_groups']:,}"
)

print(
    f"  Rows with changed formula representation: "
    f"{teacher_results['formula_changed_rows']:,}"
)

print(
    f"  Unique elements: "
    f"{len(teacher_elements)}"
)


print(
    f"\nSTUDENT"
)

print(
    f"  Rows: "
    f"{student_results['rows']:,}"
)

print(
    f"  Raw formulas: "
    f"{student_results['raw_formula_count']:,}"
)

print(
    f"  Canonical compositions: "
    f"{student_results['canonical_count']:,}"
)

print(
    f"  Raw formula identities merged: "
    f"{student_results['raw_formula_collapses']:,}"
)

print(
    f"  Canonical groups containing multiple "
    f"formula representations: "
    f"{student_results['merged_groups']:,}"
)

print(
    f"  Rows in merged groups: "
    f"{student_results['rows_in_merged_groups']:,}"
)

print(
    f"  Rows with changed formula representation: "
    f"{student_results['formula_changed_rows']:,}"
)

print(
    f"  Unique elements: "
    f"{len(student_elements)}"
)


print(
    f"\nGLOBAL ELEMENT UNIVERSE: "
    f"{len(global_elements)}"
)

print("\n" + "=" * 100)
print("AUDIT COMPLETE")
print("=" * 100)
