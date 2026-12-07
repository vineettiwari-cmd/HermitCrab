import os
import json
import pandas as pd
import numpy as np

BASE = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/RAW_TEACHER_DATA"

FILES = {
    "C2DB": os.path.join(BASE, "RAW_C2DB.csv"),
    "JARVIS_2D": os.path.join(BASE, "RAW_JARVIS_2D_STRUCTURES.csv"),
    "JARVIS_3D": os.path.join(BASE, "RAW_JARVIS_3D_STRUCTURES.csv"),
    "MATERIALS_PROJECT": os.path.join(BASE, "RAW_MATERIALS_PROJECT.csv"),
}

OUTPUT = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/RAW_TEACHER_DATA/RAW_TEACHER_COMPLETENESS_AUDIT.txt"


def structure_valid_string(x):
    if pd.isna(x):
        return False
    if isinstance(x, str):
        return len(x.strip()) > 2
    return False


def audit_dataset(name, path, id_col=None, structure_cols=None, bandgap_cols=None):

    print("\n" + "=" * 130)
    print(name)
    print("=" * 130)

    df = pd.read_csv(path)

    n_rows = len(df)
    n_cols = len(df.columns)

    print(f"\nFILE: {path}")
    print(f"ROWS: {n_rows:,}")
    print(f"COLUMNS: {n_cols:,}")

    print("\n" + "-" * 130)
    print("COLUMN COMPLETENESS")
    print("-" * 130)

    audit_rows = []

    for col in df.columns:

        non_null = int(df[col].notna().sum())
        missing = int(df[col].isna().sum())

        if df[col].dtype == "object":
            non_empty = int(
                df[col]
                .astype(str)
                .str.strip()
                .replace("nan", "")
                .replace("None", "")
                .replace("na", "")
                .ne("")
                .sum()
            )
        else:
            non_empty = non_null

        completeness = 100 * non_null / n_rows

        unique = int(df[col].nunique(dropna=True))

        audit_rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "non_null": non_null,
            "missing": missing,
            "completeness_percent": completeness,
            "unique_values": unique
        })

    audit = pd.DataFrame(audit_rows)

    print(
        audit.to_string(
            index=False,
            formatters={
                "completeness_percent": lambda x: f"{x:.4f}"
            }
        )
    )

    print("\n" + "-" * 130)
    print("IDENTIFIER AUDIT")
    print("-" * 130)

    if id_col and id_col in df.columns:

        print(f"ID COLUMN: {id_col}")
        print(f"Non-null IDs: {df[id_col].notna().sum():,}")
        print(f"Unique IDs:   {df[id_col].nunique(dropna=True):,}")
        print(f"Duplicate IDs:{df[id_col].duplicated().sum():,}")

    print("\n" + "-" * 130)
    print("STRUCTURE COMPLETENESS")
    print("-" * 130)

    if structure_cols:

        for col in structure_cols:

            if col in df.columns:

                valid = df[col].apply(structure_valid_string).sum()

                print(
                    f"{col:<25} "
                    f"{valid:,}/{n_rows:,} "
                    f"({100 * valid / n_rows:.4f}%)"
                )

        if all(col in df.columns for col in structure_cols):

            mask = pd.Series(True, index=df.index)

            for col in structure_cols:
                mask &= df[col].apply(structure_valid_string)

            print(
                f"\nALL REQUIRED STRUCTURE FIELDS: "
                f"{mask.sum():,}/{n_rows:,} "
                f"({100 * mask.sum() / n_rows:.4f}%)"
            )

    print("\n" + "-" * 130)
    print("BANDGAP COMPLETENESS")
    print("-" * 130)

    if bandgap_cols:

        for col in bandgap_cols:

            if col in df.columns:

                values = pd.to_numeric(df[col], errors="coerce")

                available = values.notna().sum()
                negative = (values < 0).sum()
                zero = (values == 0).sum()
                positive = (values > 0).sum()

                print(f"\n{col}")
                print(f"Available : {available:,} ({100 * available / n_rows:.4f}%)")
                print(f"Missing   : {n_rows - available:,}")
                print(f"Negative  : {negative:,}")
                print(f"Zero      : {zero:,}")
                print(f"Positive  : {positive:,}")

                if available > 0:
                    print(f"Min       : {values.min():.6f}")
                    print(f"Max       : {values.max():.6f}")
                    print(f"Mean      : {values.mean():.6f}")

    print("\n" + "-" * 130)
    print("FULL ROW COMPLETENESS")
    print("-" * 130)

    completeness = df.notna().sum(axis=1) / n_cols * 100

    print(f"Mean row completeness : {completeness.mean():.4f}%")
    print(f"Median row completeness: {completeness.median():.4f}%")
    print(f"Minimum row completeness: {completeness.min():.4f}%")
    print(f"Maximum row completeness: {completeness.max():.4f}%")

    return audit


def main():

    print("=" * 130)
    print("RAW TEACHER DATA — FULL COMPLETENESS AUDIT")
    print("=" * 130)

    all_audits = {}

    all_audits["C2DB"] = audit_dataset(
        "C2DB",
        FILES["C2DB"],
        id_col="unique_id",
        structure_cols=[
            "chemical_symbols",
            "atomic_numbers",
            "positions",
            "cell",
            "pbc"
        ],
        bandgap_cols=[
            "gap",
            "gap_hse",
            "gap_gw",
            "gap_u"
        ]
    )

    all_audits["JARVIS_2D"] = audit_dataset(
        "JARVIS_2D",
        FILES["JARVIS_2D"],
        id_col="source_id",
        structure_cols=[
            "elements",
            "atomic_numbers",
            "positions",
            "cell",
            "pbc"
        ],
        bandgap_cols=[
            "optb88vdw_bandgap_eV",
            "mbj_bandgap_eV",
            "hse_bandgap_eV"
        ]
    )

    all_audits["JARVIS_3D"] = audit_dataset(
        "JARVIS_3D",
        FILES["JARVIS_3D"],
        id_col="source_id",
        structure_cols=[
            "elements",
            "atomic_numbers",
            "positions",
            "cell",
            "pbc"
        ],
        bandgap_cols=[
            "optb88vdw_bandgap_eV",
            "mbj_bandgap_eV",
            "hse_bandgap_eV"
        ]
    )

    all_audits["MATERIALS_PROJECT"] = audit_dataset(
        "MATERIALS_PROJECT",
        FILES["MATERIALS_PROJECT"],
        id_col="material_id",
        structure_cols=[
            "structure"
        ],
        bandgap_cols=[
            "band_gap"
        ]
    )

    print("\n" + "=" * 130)
    print("GLOBAL SUMMARY")
    print("=" * 130)

    for name, audit in all_audits.items():

        total = len(audit)

        complete = (audit["completeness_percent"] == 100).sum()
        above_95 = (audit["completeness_percent"] >= 95).sum()
        below_50 = (audit["completeness_percent"] < 50).sum()

        print(f"\n{name}")
        print(f"Columns: {total}")
        print(f"100% complete columns: {complete}")
        print(f">=95% complete columns: {above_95}")
        print(f"<50% complete columns: {below_50}")

    print("\n" + "=" * 130)
    print("AUDIT COMPLETE")
    print("=" * 130)


if __name__ == "__main__":
    main()
