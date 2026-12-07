#!/usr/bin/env python3

import os
import ast
import json
import pandas as pd
import numpy as np

BASE_DIR = os.path.expanduser("~/material_discovery_gnn")

TEACHER_FILE = os.path.join(
    BASE_DIR,
    "data",
    "teacher",
    "UNIFIED_TIERED_TEACHER_DATASET_Final.csv"
)

TIER1_FILE = os.path.join(
    BASE_DIR,
    "data",
    "composition",
    "FINAL_TIER1_LOW.csv"
)

TIER2_FILE = os.path.join(
    BASE_DIR,
    "data",
    "composition",
    "FINAL_TIER2_MID.csv"
)

TIER3_FILE = os.path.join(
    BASE_DIR,
    "data",
    "composition",
    "FINAL_TIER3_HIGH.csv"
)

MASTER_FILE = os.path.join(
    BASE_DIR,
    "data",
    "composition",
    "MASTER_MODELLING_INDEX.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

FILES = {
    "TEACHER": TEACHER_FILE,
    "TIER_1": TIER1_FILE,
    "TIER_2": TIER2_FILE,
    "TIER_3": TIER3_FILE,
    "MASTER_INDEX": MASTER_FILE
}

FORMULA_CANDIDATES = [
    "formula",
    "formula_norm",
    "formula_reduced",
    "composition"
]

LABEL_CANDIDATES = [
    "bandgap_value",
    "bandgap_eV",
    "Band_gap",
    "Band_gap_GGA",
    "Band_gap_HSE",
    "mp_bandgap_eV",
    "jarvis_optb88_bandgap_eV",
    "jarvis_mbj_bandgap_eV",
    "jarvis_hse_bandgap_eV",
    "c2db_dft_bandgap_eV",
    "c2db_hse_bandgap_eV",
    "c2db_gw_bandgap_eV"
]

STRUCTURE_COLUMN_GROUPS = {
    "standardized": [
        "atomic_numbers",
        "positions",
        "cell",
        "pbc"
    ],
    "atoms": [
        "atoms"
    ]
}


def print_banner(text):
    print("\n" + "=" * 100)
    print(text)
    print("=" * 100)


def safe_parse(value):
    if pd.isna(value):
        return None

    if isinstance(value, (list, dict)):
        return value

    text = str(value).strip()

    if text == "":
        return None

    try:
        return json.loads(text)
    except Exception:
        pass

    try:
        return ast.literal_eval(text)
    except Exception:
        return None


def find_first_existing_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def is_valid_formula(value):
    if pd.isna(value):
        return False

    text = str(value).strip()

    if text == "":
        return False

    if text.lower() == "nan":
        return False

    return True


def is_valid_numeric(value):
    try:
        x = float(value)

        if np.isnan(x):
            return False

        if np.isinf(x):
            return False

        return True

    except Exception:
        return False


def validate_standardized_structure(row):
    try:
        atomic_numbers = safe_parse(row["atomic_numbers"])
        positions = safe_parse(row["positions"])
        cell = safe_parse(row["cell"])
        pbc = safe_parse(row["pbc"])

        if atomic_numbers is None:
            return False, "missing_atomic_numbers"

        if positions is None:
            return False, "missing_positions"

        if cell is None:
            return False, "missing_cell"

        if pbc is None:
            return False, "missing_pbc"

        if not isinstance(atomic_numbers, (list, tuple)):
            return False, "invalid_atomic_numbers_type"

        if not isinstance(positions, (list, tuple)):
            return False, "invalid_positions_type"

        if len(atomic_numbers) == 0:
            return False, "empty_atomic_numbers"

        if len(positions) == 0:
            return False, "empty_positions"

        if len(atomic_numbers) != len(positions):
            return False, "atom_position_length_mismatch"

        atomic_numbers = [int(x) for x in atomic_numbers]

        if any(x <= 0 for x in atomic_numbers):
            return False, "invalid_atomic_number"

        if any(x > 118 for x in atomic_numbers):
            return False, "atomic_number_above_118"

        for position in positions:
            if not isinstance(position, (list, tuple)):
                return False, "invalid_position_type"

            if len(position) != 3:
                return False, "invalid_position_dimension"

            for coordinate in position:
                if not is_valid_numeric(coordinate):
                    return False, "invalid_position_coordinate"

        if not isinstance(cell, (list, tuple)):
            return False, "invalid_cell_type"

        if len(cell) != 3:
            return False, "invalid_cell_dimension"

        for vector in cell:
            if not isinstance(vector, (list, tuple)):
                return False, "invalid_cell_vector_type"

            if len(vector) != 3:
                return False, "invalid_cell_vector_dimension"

            for coordinate in vector:
                if not is_valid_numeric(coordinate):
                    return False, "invalid_cell_coordinate"

        if not isinstance(pbc, (list, tuple)):
            return False, "invalid_pbc_type"

        if len(pbc) != 3:
            return False, "invalid_pbc_dimension"

        return True, "valid"

    except Exception as e:
        return False, f"exception_{type(e).__name__}"


def validate_atoms_structure(value):
    parsed = safe_parse(value)

    if parsed is None:
        return False, "atoms_parse_failed"

    if isinstance(parsed, dict):

        has_elements = (
            "elements" in parsed
            or "atomic_numbers" in parsed
            or "symbols" in parsed
        )

        has_positions = (
            "positions" in parsed
            or "coords" in parsed
            or "cart_coords" in parsed
        )

        if not has_elements:
            return False, "atoms_missing_elements"

        if not has_positions:
            return False, "atoms_missing_positions"

        return True, "valid"

    return False, "atoms_invalid_type"


def audit_teacher_structure(df):
    standardized_available = all(
        col in df.columns
        for col in STRUCTURE_COLUMN_GROUPS["standardized"]
    )

    atoms_available = "atoms" in df.columns

    valid_count = 0
    invalid_count = 0
    reasons = {}

    for _, row in df.iterrows():

        if standardized_available:
            valid, reason = validate_standardized_structure(row)

        elif atoms_available:
            valid, reason = validate_atoms_structure(row["atoms"])

        else:
            valid = False
            reason = "no_recognized_structure_columns"

        if valid:
            valid_count += 1
        else:
            invalid_count += 1
            reasons[reason] = reasons.get(reason, 0) + 1

    total = len(df)

    return {
        "total_teacher_records": total,
        "structurally_valid": valid_count,
        "structurally_invalid": invalid_count,
        "structurally_valid_pct": (
            round(valid_count / total * 100, 6)
            if total > 0
            else 0.0
        ),
        "invalid_reasons": reasons,
        "structure_format": (
            "standardized"
            if standardized_available
            else "atoms"
            if atoms_available
            else "unknown"
        )
    }


def audit_dataset(name, path):
    print_banner(f"LOADING {name}")

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        low_memory=False
    )

    print(f"Rows loaded: {len(df):,}")
    print(f"Columns loaded: {len(df.columns):,}")

    formula_col = find_first_existing_column(
        df,
        FORMULA_CANDIDATES
    )

    label_col = find_first_existing_column(
        df,
        LABEL_CANDIDATES
    )

    formula_missing = None
    label_missing = None
    invalid_labels = None
    zero_labels = None
    negative_labels = None

    if formula_col is not None:
        formula_valid = df[formula_col].apply(
            is_valid_formula
        )

        formula_missing = int(
            (~formula_valid).sum()
        )

    if label_col is not None:

        numeric_labels = pd.to_numeric(
            df[label_col],
            errors="coerce"
        )

        label_missing = int(
            numeric_labels.isna().sum()
        )

        invalid_labels = int(
            (~np.isfinite(
                numeric_labels.fillna(np.nan)
            )).sum()
        )

        zero_labels = int(
            (numeric_labels == 0).sum()
        )

        negative_labels = int(
            (numeric_labels < 0).sum()
        )

    duplicate_rows = int(
        df.duplicated().sum()
    )

    return {
        "name": name,
        "path": path,
        "df": df,
        "rows": len(df),
        "columns": len(df.columns),
        "formula_column": formula_col,
        "label_column": label_col,
        "formula_missing": formula_missing,
        "label_missing": label_missing,
        "invalid_labels": invalid_labels,
        "zero_labels": zero_labels,
        "negative_labels": negative_labels,
        "duplicate_rows": duplicate_rows
    }


def get_crabnet_readiness(result):

    formula_col = result["formula_column"]
    label_col = result["label_column"]

    if formula_col is None:
        return (
            "NOT_READY",
            "formula_column_missing"
        )

    if label_col is None:
        return (
            "NOT_READY",
            "label_column_missing"
        )

    if result["formula_missing"] > 0:
        return (
            "NOT_READY",
            f"missing_formula_rows={result['formula_missing']}"
        )

    if result["label_missing"] > 0:
        return (
            "NOT_READY",
            f"missing_label_rows={result['label_missing']}"
        )

    return (
        "READY",
        f"formula_column={formula_col}|label_column={label_col}"
    )


def write_csv(df, filename):

    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    df.to_csv(
        path,
        index=False,
        lineterminator="\n"
    )

    print(f"Overwritten: {path}")

    return path


def main():

    print_banner(
        "FINAL PUBLISHABLE DATASET AUDIT"
    )

    results = {}

    for name, path in FILES.items():
        results[name] = audit_dataset(
            name,
            path
        )

    teacher_df = results["TEACHER"]["df"]

    print_banner(
        "TEACHER STRUCTURE AUDIT"
    )

    teacher_structure = audit_teacher_structure(
        teacher_df
    )

    for key, value in teacher_structure.items():

        if key == "invalid_reasons":
            continue

        print(f"{key}: {value}")

    if teacher_structure["invalid_reasons"]:
        print("\nInvalid structure reasons:")

        for reason, count in sorted(
            teacher_structure[
                "invalid_reasons"
            ].items(),
            key=lambda x: x[1],
            reverse=True
        ):
            print(
                f"  {reason}: {count:,}"
            )

    print_banner(
        "DATASET SUMMARY"
    )

    summary_rows = []

    for name, result in results.items():

        print(
            f"{name:15s} "
            f"rows={result['rows']:,} "
            f"columns={result['columns']:,} "
            f"formula={result['formula_column']} "
            f"label={result['label_column']}"
        )

        summary_rows.append({
            "dataset": name,
            "rows": result["rows"],
            "columns": result["columns"],
            "formula_column": result[
                "formula_column"
            ],
            "label_column": result[
                "label_column"
            ],
            "missing_formula_rows": result[
                "formula_missing"
            ],
            "missing_label_rows": result[
                "label_missing"
            ],
            "zero_bandgap_rows": result[
                "zero_labels"
            ],
            "negative_bandgap_rows": result[
                "negative_labels"
            ],
            "duplicate_full_rows": result[
                "duplicate_rows"
            ]
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    write_csv(
        summary_df,
        "FINAL_DATASET_AUDIT_SUMMARY.csv"
    )

    print_banner(
        "CRABNET MODELLING READINESS"
    )

    readiness_rows = []

    for name in [
        "TIER_1",
        "TIER_2",
        "TIER_3",
        "MASTER_INDEX"
    ]:

        result = results[name]

        status, details = get_crabnet_readiness(
            result
        )

        print(
            f"CRABNET | {name} | "
            f"{status} | {details}"
        )

        readiness_rows.append({
            "model": "CRABNET",
            "dataset": name,
            "status": status,
            "details": details
        })

    teacher_required = [
        "atomic_numbers",
        "positions",
        "cell",
        "pbc"
    ]

    teacher_missing = [
        col
        for col in teacher_required
        if col not in teacher_df.columns
    ]

    if (
        len(teacher_missing) == 0
        and teacher_structure[
            "structurally_invalid"
        ] == 0
    ):
        teacher_status = "READY"
        teacher_details = (
            "all_required_structure_columns_present"
        )
    else:
        teacher_status = "NOT_READY"
        teacher_details = (
            f"missing_columns={teacher_missing}"
            f"|invalid_structures="
            f"{teacher_structure['structurally_invalid']}"
        )

    print(
        f"ALIGNN | TEACHER | "
        f"{teacher_status} | "
        f"{teacher_details}"
    )

    readiness_rows.append({
        "model": "ALIGNN",
        "dataset": "TEACHER",
        "status": teacher_status,
        "details": teacher_details
    })

    master_df = results[
        "MASTER_INDEX"
    ]["df"]

    teacher_formula_col = find_first_existing_column(
        teacher_df,
        FORMULA_CANDIDATES
    )

    master_formula_col = find_first_existing_column(
        master_df,
        FORMULA_CANDIDATES
    )

    if (
        teacher_formula_col is not None
        and master_formula_col is not None
    ):

        teacher_formulas = set(
            teacher_df[
                teacher_formula_col
            ]
            .dropna()
            .astype(str)
            .str.strip()
        )

        master_formulas = set(
            master_df[
                master_formula_col
            ]
            .dropna()
            .astype(str)
            .str.strip()
        )

        overlap = (
            teacher_formulas
            &
            master_formulas
        )

        overlap_count = len(overlap)

        if overlap_count > 0:
            distill_status = "READY"
            distill_details = (
                f"unique_formula_overlap="
                f"{overlap_count:,}"
            )
        else:
            distill_status = "NOT_READY"
            distill_details = (
                "no_formula_overlap"
            )

    else:

        overlap_count = 0

        distill_status = "NOT_READY"

        distill_details = (
            "formula_column_missing"
        )

    print(
        f"LATENT_DISTILLATION | "
        f"TEACHER_MASTER_OVERLAP | "
        f"{distill_status} | "
        f"{distill_details}"
    )

    readiness_rows.append({
        "model": "LATENT_DISTILLATION",
        "dataset": (
            "TEACHER_MASTER_OVERLAP"
        ),
        "status": distill_status,
        "details": distill_details
    })

    readiness_df = pd.DataFrame(
        readiness_rows
    )

    write_csv(
        readiness_df,
        "FINAL_MODELLING_READINESS.csv"
    )

    print_banner(
        "PUBLISHABLE DATASET STATISTICS"
    )

    publishable_rows = []

    for name, result in results.items():

        df = result["df"]

        source_col = (
            "source"
            if "source" in df.columns
            else None
        )

        tier_col = None

        for candidate in [
            "tier",
            "fidelity"
        ]:
            if candidate in df.columns:
                tier_col = candidate
                break

        method_col = (
            "method"
            if "method" in df.columns
            else None
        )

        formula_col = result[
            "formula_column"
        ]

        label_col = result[
            "label_column"
        ]

        publishable_rows.append({
            "dataset": name,
            "rows": len(df),
            "columns": len(df.columns),
            "unique_formulas": (
                int(
                    df[
                        formula_col
                    ]
                    .dropna()
                    .astype(str)
                    .nunique()
                )
                if formula_col is not None
                else None
            ),
            "unique_sources": (
                int(
                    df[
                        source_col
                    ].nunique(
                        dropna=True
                    )
                )
                if source_col is not None
                else None
            ),
            "unique_tiers": (
                int(
                    df[
                        tier_col
                    ].nunique(
                        dropna=True
                    )
                )
                if tier_col is not None
                else None
            ),
            "unique_methods": (
                int(
                    df[
                        method_col
                    ].nunique(
                        dropna=True
                    )
                )
                if method_col is not None
                else None
            ),
            "label_column": label_col,
            "min_bandgap_eV": (
                float(
                    pd.to_numeric(
                        df[label_col],
                        errors="coerce"
                    ).min()
                )
                if label_col is not None
                else None
            ),
            "max_bandgap_eV": (
                float(
                    pd.to_numeric(
                        df[label_col],
                        errors="coerce"
                    ).max()
                )
                if label_col is not None
                else None
            ),
            "mean_bandgap_eV": (
                float(
                    pd.to_numeric(
                        df[label_col],
                        errors="coerce"
                    ).mean()
                )
                if label_col is not None
                else None
            ),
            "median_bandgap_eV": (
                float(
                    pd.to_numeric(
                        df[label_col],
                        errors="coerce"
                    ).median()
                )
                if label_col is not None
                else None
            )
        })

    publishable_df = pd.DataFrame(
        publishable_rows
    )

    write_csv(
        publishable_df,
        "FINAL_PUBLISHABLE_DATASET_STATISTICS.csv"
    )

    print_banner(
        "FINAL DATASET SUMMARY"
    )

    total_rows = sum(
        result["rows"]
        for result in results.values()
    )

    print(
        f"Datasets audited: "
        f"{len(results)}"
    )

    print(
        f"Total rows across files: "
        f"{total_rows:,}"
    )

    print()

    for name, result in results.items():
        print(
            f"{name:15s} "
            f"rows={result['rows']:,} "
            f"columns={result['columns']:,}"
        )

    print()

    print(
        "Teacher structure audit:"
    )

    print(
        f"  total_teacher_records: "
        f"{teacher_structure['total_teacher_records']}"
    )

    print(
        f"  structurally_valid: "
        f"{teacher_structure['structurally_valid']}"
    )

    print(
        f"  structurally_invalid: "
        f"{teacher_structure['structurally_invalid']}"
    )

    print(
        f"  structurally_valid_pct: "
        f"{teacher_structure['structurally_valid_pct']}"
    )

    print()

    print(
        "Modelling readiness:"
    )

    for _, row in readiness_df.iterrows():

        print(
            f"  {row['model']} | "
            f"{row['dataset']} | "
            f"{row['status']} | "
            f"{row['details']}"
        )

    print()

    print(
        f"Teacher-master composition overlap: "
        f"{overlap_count:,} unique formulas"
    )

    print_banner(
        "FINAL AUDIT COMPLETE"
    )

    print(
        "Report directory:"
    )

    print(
        OUTPUT_DIR
    )


if __name__ == "__main__":
    main()
