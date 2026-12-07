#!/usr/bin/env python3
"""
FINAL MODELLING DATA AUDIT
==========================

Read-only final audit for:

1. UNIFIED_TIERED_TEACHER_DATASET_Final.csv
2. FINAL_TIER1_LOW.csv
3. FINAL_TIER2_MID.csv
4. FINAL_TIER3_HIGH.csv
5. MASTER_MODELLING_INDEX.csv

The audit is intended to establish modelling readiness and produce
publishable dataset statistics.

NO INPUT FILE IS MODIFIED.

OUTPUTS
-------
data/processed/
    FINAL_DATASET_AUDIT_REPORT.txt
    FINAL_DATASET_FILE_INVENTORY.csv
    FINAL_DATASET_SCHEMA_AUDIT.csv
    FINAL_DATASET_COMPLETENESS_AUDIT.csv
    FINAL_DATASET_LABEL_AUDIT.csv
    FINAL_DATASET_TIER_AUDIT.csv
    FINAL_DATASET_DUPLICATE_AUDIT.csv
    FINAL_DATASET_SOURCE_AUDIT.csv
    FINAL_DATASET_OVERLAP_AUDIT.csv
    FINAL_DATASET_MODELLING_READINESS.csv
"""

import os
import json
import ast
import math
import hashlib
from collections import Counter

import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = os.path.expanduser("~/material_discovery_gnn")

TEACHER_DIR = os.path.join(PROJECT_ROOT, "data", "teacher")
COMPOSITION_DIR = os.path.join(PROJECT_ROOT, "data", "composition")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

os.makedirs(OUTPUT_DIR, exist_ok=True)


FILES = {
    "TEACHER": os.path.join(
        TEACHER_DIR,
        "UNIFIED_TIERED_TEACHER_DATASET_Final.csv"
    ),

    "TIER_1": os.path.join(
        COMPOSITION_DIR,
        "FINAL_TIER1_LOW.csv"
    ),

    "TIER_2": os.path.join(
        COMPOSITION_DIR,
        "FINAL_TIER2_MID.csv"
    ),

    "TIER_3": os.path.join(
        COMPOSITION_DIR,
        "FINAL_TIER3_HIGH.csv"
    ),

    "MASTER_INDEX": os.path.join(
        COMPOSITION_DIR,
        "MASTER_MODELLING_INDEX.csv"
    ),
}


VALID_TIERS = {
    "TIER_1",
    "TIER_2",
    "TIER_3",
}


STRUCTURAL_COLUMNS = [
    "elements",
    "atomic_numbers",
    "positions",
    "cell",
    "pbc",
]


PREFERRED_ID_COLUMNS = [
    "source_id",
    "id",
    "jid",
    "material_id",
]


PREFERRED_FORMULA_COLUMNS = [
    "formula",
    "formula_reduced",
    "reduced_formula",
]


LABEL_COLUMNS = [
    "bandgap_eV",
    "band_gap",
    "bandgap",
    "target",
]


# =============================================================================
# REPORT HELPERS
# =============================================================================

report_lines = []


def log(message=""):
    print(message)
    report_lines.append(str(message))


def divider(char="=", width=100):
    log(char * width)


def section(title):
    log()
    divider("=")
    log(title)
    divider("=")


def safe_pct(numerator, denominator):
    if denominator == 0:
        return 0.0
    return 100.0 * numerator / denominator


def clean_string(x):
    if pd.isna(x):
        return None

    x = str(x).strip()

    if x == "":
        return None

    if x.lower() in {
        "nan",
        "none",
        "null",
        "na",
        "n/a",
    }:
        return None

    return x


def first_existing_column(df, candidates):

    for column in candidates:
        if column in df.columns:
            return column

    return None


def finite_numeric(series):

    numeric = pd.to_numeric(series, errors="coerce")

    return numeric[
        np.isfinite(numeric)
    ]


def stable_hash(value):

    if value is None:
        return None

    return hashlib.sha256(
        str(value).encode("utf-8")
    ).hexdigest()


# =============================================================================
# STRUCTURE PARSING
# =============================================================================

def parse_json_like(value):

    if pd.isna(value):
        return None

    if isinstance(value, (list, dict)):
        return value

    value = str(value).strip()

    if value == "":
        return None

    try:
        return json.loads(value)

    except Exception:
        pass

    try:
        return ast.literal_eval(value)

    except Exception:
        return None


def validate_structure_row(row):

    """
    Returns:

    valid : bool
    reasons : list[str]
    """

    reasons = []

    # -------------------------------------------------------------------------
    # ELEMENTS
    # -------------------------------------------------------------------------

    elements = parse_json_like(
        row.get("elements")
    )

    if not isinstance(elements, list) or len(elements) == 0:
        reasons.append("invalid_elements")

    # -------------------------------------------------------------------------
    # ATOMIC NUMBERS
    # -------------------------------------------------------------------------

    atomic_numbers = parse_json_like(
        row.get("atomic_numbers")
    )

    if not isinstance(atomic_numbers, list) or len(atomic_numbers) == 0:
        reasons.append("invalid_atomic_numbers")

    # -------------------------------------------------------------------------
    # POSITIONS
    # -------------------------------------------------------------------------

    positions = parse_json_like(
        row.get("positions")
    )

    if not isinstance(positions, list) or len(positions) == 0:

        reasons.append("invalid_positions")

    else:

        for position in positions:

            if not isinstance(position, (list, tuple)):

                reasons.append("position_not_vector")
                break

            if len(position) != 3:

                reasons.append("position_not_3d")
                break

            try:

                values = np.asarray(
                    position,
                    dtype=float
                )

                if not np.all(np.isfinite(values)):

                    reasons.append("nonfinite_position")
                    break

            except Exception:

                reasons.append("non_numeric_position")
                break

    # -------------------------------------------------------------------------
    # CELL
    # -------------------------------------------------------------------------

    cell = parse_json_like(
        row.get("cell")
    )

    if (
        not isinstance(cell, list)
        or len(cell) != 3
    ):

        reasons.append("invalid_cell")

    else:

        try:

            matrix = np.asarray(
                cell,
                dtype=float
            )

            if matrix.shape != (3, 3):

                reasons.append("cell_not_3x3")

            elif not np.all(np.isfinite(matrix)):

                reasons.append("nonfinite_cell")

            else:

                determinant = np.linalg.det(
                    matrix
                )

                if (
                    not np.isfinite(determinant)
                    or abs(determinant) < 1e-12
                ):

                    reasons.append(
                        "singular_cell"
                    )

        except Exception:

            reasons.append(
                "non_numeric_cell"
            )

    # -------------------------------------------------------------------------
    # PBC
    # -------------------------------------------------------------------------

    pbc = parse_json_like(
        row.get("pbc")
    )

    if (
        not isinstance(pbc, list)
        or len(pbc) != 3
    ):

        reasons.append("invalid_pbc")

    # -------------------------------------------------------------------------
    # LENGTH CONSISTENCY
    # -------------------------------------------------------------------------

    if (
        isinstance(elements, list)
        and isinstance(atomic_numbers, list)
        and isinstance(positions, list)
    ):

        n = len(elements)

        if len(atomic_numbers) != n:

            reasons.append(
                "elements_atomic_number_length_mismatch"
            )

        if len(positions) != n:

            reasons.append(
                "elements_position_length_mismatch"
            )

    return (
        len(reasons) == 0,
        reasons
    )


# =============================================================================
# DATA LOADING
# =============================================================================

def load_dataset(name, path):

    section(
        f"LOADING {name}"
    )

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Missing dataset:\n{path}"
        )

    file_size = os.path.getsize(path)

    log(f"File: {path}")
    log(
        f"File size: "
        f"{file_size / (1024 ** 2):.2f} MB"
    )

    df = pd.read_csv(
        path,
        low_memory=False
    )

    log(f"Rows loaded: {len(df):,}")
    log(f"Columns loaded: {len(df.columns):,}")

    return df, file_size


# =============================================================================
# FILE INVENTORY
# =============================================================================

def audit_file_inventory(
    name,
    path,
    df,
    file_size
):

    return {
        "dataset": name,
        "file": os.path.basename(path),
        "path": path,
        "rows": len(df),
        "columns": len(df.columns),
        "file_size_MB": round(
            file_size / (1024 ** 2),
            3
        ),
    }


# =============================================================================
# SCHEMA AUDIT
# =============================================================================

def audit_schema(
    name,
    df
):

    rows = []

    for column in df.columns:

        rows.append({

            "dataset": name,

            "column": column,

            "dtype": str(
                df[column].dtype
            ),

            "non_null": int(
                df[column].notna().sum()
            ),

            "missing": int(
                df[column].isna().sum()
            ),

            "missing_pct": round(
                safe_pct(
                    df[column].isna().sum(),
                    len(df)
                ),
                6
            ),

            "n_unique": int(
                df[column].nunique(
                    dropna=True
                )
            ),
        })

    return rows


# =============================================================================
# COMPLETENESS AUDIT
# =============================================================================

def audit_completeness(
    name,
    df
):

    rows = []

    for column in df.columns:

        missing = int(
            df[column].isna().sum()
        )

        rows.append({

            "dataset": name,

            "column": column,

            "present": int(
                len(df) - missing
            ),

            "missing": missing,

            "present_pct": round(
                safe_pct(
                    len(df) - missing,
                    len(df)
                ),
                6
            ),

            "missing_pct": round(
                safe_pct(
                    missing,
                    len(df)
                ),
                6
            ),
        })

    return rows


# =============================================================================
# LABEL AUDIT
# =============================================================================

def find_label_column(df):

    for column in LABEL_COLUMNS:

        if column in df.columns:

            return column

    return None


def audit_labels(
    name,
    df
):

    rows = []

    candidate_columns = []

    if "bandgap_eV" in df.columns:

        candidate_columns.append(
            "bandgap_eV"
        )

    for column in df.columns:

        lower = column.lower()

        if (
            "bandgap" in lower
            or "band_gap" in lower
        ):

            if column not in candidate_columns:

                candidate_columns.append(
                    column
                )

    for column in candidate_columns:

        numeric = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        finite = numeric[
            np.isfinite(numeric)
        ]

        rows.append({

            "dataset": name,

            "label_column": column,

            "total_rows": len(df),

            "numeric_values": int(
                finite.shape[0]
            ),

            "missing_or_non_numeric": int(
                len(df) -
                finite.shape[0]
            ),

            "negative_values": int(
                (finite < 0).sum()
            ),

            "zero_values": int(
                (finite == 0).sum()
            ),

            "positive_values": int(
                (finite > 0).sum()
            ),

            "min_eV": (
                float(finite.min())
                if len(finite)
                else np.nan
            ),

            "max_eV": (
                float(finite.max())
                if len(finite)
                else np.nan
            ),

            "mean_eV": (
                float(finite.mean())
                if len(finite)
                else np.nan
            ),

            "median_eV": (
                float(finite.median())
                if len(finite)
                else np.nan
            ),

            "std_eV": (
                float(finite.std())
                if len(finite)
                else np.nan
            ),

            "p01_eV": (
                float(
                    finite.quantile(
                        0.01
                    )
                )
                if len(finite)
                else np.nan
            ),

            "p99_eV": (
                float(
                    finite.quantile(
                        0.99
                    )
                )
                if len(finite)
                else np.nan
            ),
        })

    return rows


# =============================================================================
# TIER AUDIT
# =============================================================================

def audit_tiers(
    name,
    df
):

    rows = []

    if "tier" not in df.columns:

        return [{

            "dataset": name,

            "tier": None,

            "records": 0,

            "status":
                "NO_TIER_COLUMN",

        }]

    values = (
        df["tier"]
        .astype(str)
        .str.strip()
    )

    counts = (
        values
        .value_counts(
            dropna=False
        )
    )

    for tier, count in counts.items():

        tier_string = (
            clean_string(tier)
        )

        status = (
            "VALID"
            if tier_string in VALID_TIERS
            else "INVALID"
        )

        rows.append({

            "dataset": name,

            "tier": tier_string,

            "records": int(count),

            "status": status,
        })

    return rows


# =============================================================================
# DUPLICATE AUDIT
# =============================================================================

def audit_duplicates(
    name,
    df
):

    id_column = first_existing_column(
        df,
        PREFERRED_ID_COLUMNS
    )

    formula_column = first_existing_column(
        df,
        PREFERRED_FORMULA_COLUMNS
    )

    rows = []

    # -------------------------------------------------------------------------
    # FULL ROW DUPLICATES
    # -------------------------------------------------------------------------

    full_duplicates = int(
        df.duplicated().sum()
    )

    rows.append({

        "dataset": name,

        "duplicate_type":
            "full_row_duplicate",

        "key_columns":
            "ALL_COLUMNS",

        "duplicate_rows":
            full_duplicates,
    })

    # -------------------------------------------------------------------------
    # ID DUPLICATES
    # -------------------------------------------------------------------------

    if id_column:

        duplicate_rows = int(
            df.duplicated(
                subset=[id_column],
                keep=False
            ).sum()
        )

        rows.append({

            "dataset": name,

            "duplicate_type":
                "id_duplicate",

            "key_columns":
                id_column,

            "duplicate_rows":
                duplicate_rows,
        })

    # -------------------------------------------------------------------------
    # FORMULA DUPLICATES
    # -------------------------------------------------------------------------

    if formula_column:

        duplicate_rows = int(
            df.duplicated(
                subset=[formula_column],
                keep=False
            ).sum()
        )

        rows.append({

            "dataset": name,

            "duplicate_type":
                "formula_duplicate",

            "key_columns":
                formula_column,

            "duplicate_rows":
                duplicate_rows,
        })

    # -------------------------------------------------------------------------
    # MODELLING KEY
    # -------------------------------------------------------------------------

    modelling_columns = [

        c for c in [
            "source",
            "source_id",
            "tier",
            "label_method",
            "label_column",
        ]

        if c in df.columns
    ]

    if modelling_columns:

        duplicate_rows = int(
            df.duplicated(
                subset=modelling_columns,
                keep=False
            ).sum()
        )

        rows.append({

            "dataset": name,

            "duplicate_type":
                "modelling_key_duplicate",

            "key_columns":
                "|".join(
                    modelling_columns
                ),

            "duplicate_rows":
                duplicate_rows,
        })

    return rows


# =============================================================================
# SOURCE AUDIT
# =============================================================================

def audit_sources(
    name,
    df
):

    rows = []

    source_column = (
        "source"
        if "source" in df.columns
        else None
    )

    if source_column is None:

        return [{

            "dataset": name,

            "source": None,

            "records": len(df),

            "status":
                "NO_SOURCE_COLUMN",
        }]

    counts = (
        df[source_column]
        .fillna("MISSING")
        .astype(str)
        .value_counts()
    )

    for source, count in counts.items():

        rows.append({

            "dataset": name,

            "source": source,

            "records": int(count),

            "records_pct": round(
                safe_pct(
                    count,
                    len(df)
                ),
                6
            ),
        })

    return rows


# =============================================================================
# TEACHER STRUCTURAL AUDIT
# =============================================================================

def audit_teacher_structures(df):

    section(
        "TEACHER STRUCTURAL VALIDATION"
    )

    required = [
        "elements",
        "atomic_numbers",
        "positions",
        "cell",
        "pbc",
    ]

    missing_columns = [
        c for c in required
        if c not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Teacher dataset missing "
            f"structural columns: "
            f"{missing_columns}"
        )

    valid_count = 0

    invalid_count = 0

    reason_counter = Counter()

    for index, row in df.iterrows():

        valid, reasons = (
            validate_structure_row(
                row
            )
        )

        if valid:

            valid_count += 1

        else:

            invalid_count += 1

            for reason in reasons:

                reason_counter[
                    reason
                ] += 1

        if (
            (index + 1) % 5000 == 0
            or index + 1 == len(df)
        ):

            log(
                f"Processed "
                f"{index + 1:,}/"
                f"{len(df):,} | "
                f"valid={valid_count:,} | "
                f"invalid={invalid_count:,}"
            )

    rows = []

    rows.append({

        "metric":
            "total_teacher_records",

        "value":
            len(df),
    })

    rows.append({

        "metric":
            "structurally_valid",

        "value":
            valid_count,
    })

    rows.append({

        "metric":
            "structurally_invalid",

        "value":
            invalid_count,
    })

    rows.append({

        "metric":
            "structurally_valid_pct",

        "value":
            round(
                safe_pct(
                    valid_count,
                    len(df)
                ),
                6
            ),
    })

    for reason, count in (
        reason_counter.most_common()
    ):

        rows.append({

            "metric":
                f"invalid_reason::{reason}",

            "value":
                count,
        })

    return rows


# =============================================================================
# FORMULA AUDIT
# =============================================================================

def formula_series(df):

    formula_column = (
        first_existing_column(
            df,
            PREFERRED_FORMULA_COLUMNS
        )
    )

    if formula_column is None:

        return None, None

    series = (
        df[formula_column]
        .apply(clean_string)
    )

    return (
        formula_column,
        series
    )


# =============================================================================
# CROSS DATASET OVERLAP
# =============================================================================

def audit_overlap(
    loaded
):

    section(
        "CROSS-DATASET OVERLAP"
    )

    rows = []

    formula_sets = {}

    for name, df in loaded.items():

        formula_column, formulas = (
            formula_series(df)
        )

        if formulas is None:

            continue

        formula_set = set(
            formulas.dropna()
        )

        formula_sets[name] = (
            formula_set
        )

        rows.append({

            "comparison":
                f"{name}_UNIQUE_FORMULAS",

            "dataset_a":
                name,

            "dataset_b":
                None,

            "formula_overlap":
                len(formula_set),

            "jaccard_similarity":
                1.0,
        })

    names = list(
        formula_sets.keys()
    )

    for i in range(len(names)):

        for j in range(
            i + 1,
            len(names)
        ):

            a = names[i]
            b = names[j]

            set_a = (
                formula_sets[a]
            )

            set_b = (
                formula_sets[b]
            )

            intersection = (
                set_a &
                set_b
            )

            union = (
                set_a |
                set_b
            )

            jaccard = (
                len(intersection) /
                len(union)
                if union
                else 0
            )

            rows.append({

                "comparison":
                    f"{a}_VS_{b}",

                "dataset_a":
                    a,

                "dataset_b":
                    b,

                "formula_overlap":
                    len(
                        intersection
                    ),

                "jaccard_similarity":
                    round(
                        jaccard,
                        8
                    ),
            })

    # -------------------------------------------------------------------------
    # TEACHER vs MASTER
    # -------------------------------------------------------------------------

    if (
        "TEACHER" in formula_sets
        and "MASTER_INDEX" in formula_sets
    ):

        overlap = (
            formula_sets["TEACHER"]
            &
            formula_sets[
                "MASTER_INDEX"
            ]
        )

        log()

        log(
            "Teacher ↔ Master "
            "composition overlap"
        )

        log(
            f"Unique formulas in overlap: "
            f"{len(overlap):,}"
        )

    return rows


# =============================================================================
# MODELLING READINESS
# =============================================================================

def modelling_readiness(
    loaded
):

    rows = []

    # -------------------------------------------------------------------------
    # ALIGNN
    # -------------------------------------------------------------------------

    teacher = loaded.get(
        "TEACHER"
    )

    if teacher is not None:

        required = {

            "formula",
            "elements",
            "atomic_numbers",
            "positions",
            "cell",
            "pbc",
            "tier",
            "bandgap_eV",
        }

        missing = (
            required -
            set(
                teacher.columns
            )
        )

        rows.append({

            "model":
                "ALIGNN",

            "dataset":
                "TEACHER",

            "requirement":
                "required_columns",

            "status":
                (
                    "READY"
                    if not missing
                    else "NOT_READY"
                ),

            "details":
                (
                    "all_required_columns_present"
                    if not missing
                    else
                    "missing:"
                    +
                    ",".join(
                        sorted(
                            missing
                        )
                    )
                ),
        })

    # -------------------------------------------------------------------------
    # CRABNET
    # -------------------------------------------------------------------------

    for name in [
        "TIER_1",
        "TIER_2",
        "TIER_3",
        "MASTER_INDEX",
    ]:

        df = loaded.get(name)

        if df is None:

            continue

        formula_column = (
            first_existing_column(
                df,
                PREFERRED_FORMULA_COLUMNS
            )
        )

        label_column = (
            find_label_column(
                df
            )
        )

        status = (
            "READY"
            if (
                formula_column
                and label_column
            )
            else "NOT_READY"
        )

        details = []

        details.append(
            f"formula_column={formula_column}"
        )

        details.append(
            f"label_column={label_column}"
        )

        rows.append({

            "model":
                "CRABNET",

            "dataset":
                name,

            "requirement":
                "formula_and_label",

            "status":
                status,

            "details":
                "|".join(
                    details
                ),
        })

    # -------------------------------------------------------------------------
    # DISTILLATION
    # -------------------------------------------------------------------------

    if (
        "TEACHER" in loaded
        and "MASTER_INDEX" in loaded
    ):

        teacher_formula_col, teacher_formulas = (
            formula_series(
                loaded[
                    "TEACHER"
                ]
            )
        )

        master_formula_col, master_formulas = (
            formula_series(
                loaded[
                    "MASTER_INDEX"
                ]
            )
        )

        if (
            teacher_formulas is not None
            and master_formulas is not None
        ):

            overlap = (
                set(
                    teacher_formulas
                    .dropna()
                )
                &
                set(
                    master_formulas
                    .dropna()
                )
            )

            rows.append({

                "model":
                    "LATENT_DISTILLATION",

                "dataset":
                    "TEACHER_MASTER_OVERLAP",

                "requirement":
                    "formula_overlap",

                "status":
                    (
                        "READY"
                        if len(overlap) > 0
                        else "NOT_READY"
                    ),

                "details":
                    (
                        f"unique_formula_overlap="
                        f"{len(overlap):,}"
                    ),
            })

    return rows


# =============================================================================
# MAIN
# =============================================================================

def main():

    divider()
    log(
        "FINAL MODELLING DATASET "
        "AUDIT"
    )
    divider()

    log()
    log(
        "MODE: READ ONLY"
    )

    log(
        "NO INPUT DATASET WILL "
        "BE MODIFIED"
    )

    loaded = {}

    inventory_rows = []
    schema_rows = []
    completeness_rows = []
    label_rows = []
    tier_rows = []
    duplicate_rows = []
    source_rows = []

    # -------------------------------------------------------------------------
    # LOAD AND AUDIT EACH DATASET
    # -------------------------------------------------------------------------

    for name, path in FILES.items():

        df, file_size = (
            load_dataset(
                name,
                path
            )
        )

        loaded[name] = df

        inventory_rows.append(
            audit_file_inventory(
                name,
                path,
                df,
                file_size
            )
        )

        schema_rows.extend(
            audit_schema(
                name,
                df
            )
        )

        completeness_rows.extend(
            audit_completeness(
                name,
                df
            )
        )

        label_rows.extend(
            audit_labels(
                name,
                df
            )
        )

        tier_rows.extend(
            audit_tiers(
                name,
                df
            )
        )

        duplicate_rows.extend(
            audit_duplicates(
                name,
                df
            )
        )

        source_rows.extend(
            audit_sources(
                name,
                df
            )
        )

    # -------------------------------------------------------------------------
    # TEACHER STRUCTURES
    # -------------------------------------------------------------------------

    structure_rows = (
        audit_teacher_structures(
            loaded["TEACHER"]
        )
    )

    # -------------------------------------------------------------------------
    # OVERLAP
    # -------------------------------------------------------------------------

    overlap_rows = (
        audit_overlap(
            loaded
        )
    )

    # -------------------------------------------------------------------------
    # MODELLING READINESS
    # -------------------------------------------------------------------------

    readiness_rows = (
        modelling_readiness(
            loaded
        )
    )

    # -------------------------------------------------------------------------
    # SAVE CSV OUTPUTS
    # -------------------------------------------------------------------------

    section(
        "WRITING AUDIT OUTPUTS"
    )

    outputs = {

        "FINAL_DATASET_FILE_INVENTORY.csv":
            pd.DataFrame(
                inventory_rows
            ),

        "FINAL_DATASET_SCHEMA_AUDIT.csv":
            pd.DataFrame(
                schema_rows
            ),

        "FINAL_DATASET_COMPLETENESS_AUDIT.csv":
            pd.DataFrame(
                completeness_rows
            ),

        "FINAL_DATASET_LABEL_AUDIT.csv":
            pd.DataFrame(
                label_rows
            ),

        "FINAL_DATASET_TIER_AUDIT.csv":
            pd.DataFrame(
                tier_rows
            ),

        "FINAL_DATASET_DUPLICATE_AUDIT.csv":
            pd.DataFrame(
                duplicate_rows
            ),

        "FINAL_DATASET_SOURCE_AUDIT.csv":
            pd.DataFrame(
                source_rows
            ),

        "FINAL_DATASET_STRUCTURE_AUDIT.csv":
            pd.DataFrame(
                structure_rows
            ),

        "FINAL_DATASET_OVERLAP_AUDIT.csv":
            pd.DataFrame(
                overlap_rows
            ),

        "FINAL_DATASET_MODELLING_READINESS.csv":
            pd.DataFrame(
                readiness_rows
            ),
    }

    for filename, dataframe in (
        outputs.items()
    ):

        output_path = (
            os.path.join(
                OUTPUT_DIR,
                filename
            )
        )

        dataframe.to_csv(
            output_path,
            index=False
        )

        log(
            f"Wrote: "
            f"{output_path}"
        )

    # -------------------------------------------------------------------------
    # FINAL REPORT
    # -------------------------------------------------------------------------

    section(
        "FINAL DATASET SUMMARY"
    )

    total_records = sum(
        len(df)
        for df in loaded.values()
    )

    log(
        f"Datasets audited: "
        f"{len(loaded)}"
    )

    log(
        f"Total rows across files: "
        f"{total_records:,}"
    )

    log()

    for name, df in (
        loaded.items()
    ):

        log(
            f"{name:15s} "
            f"rows={len(df):,} "
            f"columns={len(df.columns):,}"
        )

    log()

    log(
        "Teacher structure audit:"
    )

    for row in structure_rows:

        log(
            f"  {row['metric']}: "
            f"{row['value']}"
        )

    log()

    log(
        "Modelling readiness:"
    )

    for row in readiness_rows:

        log(
            f"  {row['model']} | "
            f"{row['dataset']} | "
            f"{row['status']} | "
            f"{row['details']}"
        )

    report_path = (
        os.path.join(
            OUTPUT_DIR,
            "FINAL_DATASET_AUDIT_REPORT.txt"
        )
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "\n".join(
                report_lines
            )
        )

    log()

    divider()

    log(
        "FINAL AUDIT COMPLETE"
    )

    divider()

    log(
        f"Report directory:\n"
        f"{OUTPUT_DIR}"
    )


if __name__ == "__main__":

    main()
