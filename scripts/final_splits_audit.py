import os
import pandas as pd
import numpy as np
from pymatgen.core import Composition
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

BASE_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/"
SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")
AUDIT_DIR = os.path.join(SPLITS_DIR, "final_splits_audit")

os.makedirs(AUDIT_DIR, exist_ok=True)

SPLITS = ["train", "val", "test"]

FILES = {
    "teacher": {
        "train": os.path.join(SPLITS_DIR, "teacher_train.csv"),
        "val": os.path.join(SPLITS_DIR, "teacher_val.csv"),
        "test": os.path.join(SPLITS_DIR, "teacher_test.csv"),
    },
    "student": {
        "train": os.path.join(SPLITS_DIR, "student_train.csv"),
        "val": os.path.join(SPLITS_DIR, "student_val.csv"),
        "test": os.path.join(SPLITS_DIR, "student_test.csv"),
    },
}

REPORT_LINES = []

def report(line=""):
    print(line)
    REPORT_LINES.append(str(line))

def separator(char="=", width=100):
    report(char * width)

def get_elements_from_formula(formula):
    try:
        return sorted([str(el) for el in Composition(str(formula)).elements])
    except Exception:
        return []

def get_bandgap_column(df):
    candidates = [
        "bandgap_value",
        "bandgap",
        "band_gap",
        "Bandgap",
        "BandGap",
        "Eg",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    return None

separator()
report("FINAL GLOBAL TRAIN / VALIDATION / TEST SPLIT AUDIT")
separator()

report()
report(f"Audit timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report(f"Base directory: {BASE_DIR}")
report(f"Split directory: {SPLITS_DIR}")
report(f"Audit output directory: {AUDIT_DIR}")

separator()
report("1. LOADING SPLIT DATASETS")
separator()

data = {
    "teacher": {},
    "student": {},
}

for dataset_type in ["teacher", "student"]:
    report()
    report(dataset_type.upper())

    for split in SPLITS:
        path = FILES[dataset_type][split]

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required split file not found:\n{path}"
            )

        df = pd.read_csv(path, low_memory=False)

        if "composition_group_id" not in df.columns:
            raise ValueError(
                f"{path} does not contain composition_group_id"
            )

        data[dataset_type][split] = df

        report(
            f"  {split.upper():5s} | "
            f"rows={len(df):,} | "
            f"unique_compositions={df['composition_group_id'].nunique():,} | "
            f"columns={len(df.columns)}"
        )

separator()
report("2. SPLIT SIZE SUMMARY")
separator()

size_rows = []

for dataset_type in ["teacher", "student"]:
    for split in SPLITS:
        df = data[dataset_type][split]

        size_rows.append({
            "dataset": dataset_type,
            "split": split,
            "rows": len(df),
            "unique_compositions": df["composition_group_id"].nunique(),
        })

size_summary = pd.DataFrame(size_rows)

for dataset_type in ["teacher", "student"]:
    subset = size_summary[
        size_summary["dataset"] == dataset_type
    ].copy()

    total_rows = subset["rows"].sum()
    total_compositions = subset["unique_compositions"].sum()

    subset["row_fraction_pct"] = (
        subset["rows"] / total_rows * 100
    )

    subset["composition_fraction_pct"] = (
        subset["unique_compositions"]
        / total_compositions
        * 100
    )

    size_summary.loc[
        size_summary["dataset"] == dataset_type,
        "row_fraction_pct"
    ] = subset["row_fraction_pct"].values

    size_summary.loc[
        size_summary["dataset"] == dataset_type,
        "composition_fraction_pct"
    ] = subset["composition_fraction_pct"].values

    report()
    report(dataset_type.upper())

    for _, row in subset.iterrows():
        report(
            f"  {row['split'].upper():5s} | "
            f"rows={int(row['rows']):,} "
            f"({row['row_fraction_pct']:.3f}%) | "
            f"compositions={int(row['unique_compositions']):,} "
            f"({row['composition_fraction_pct']:.3f}%)"
        )

size_summary.to_csv(
    os.path.join(AUDIT_DIR, "split_size_summary.csv"),
    index=False
)

separator()
report("3. WITHIN-DATASET COMPOSITION LEAKAGE AUDIT")
separator()

leakage_rows = []

for dataset_type in ["teacher", "student"]:

    split_sets = {
        split: set(
            data[dataset_type][split][
                "composition_group_id"
            ].astype(str)
        )
        for split in SPLITS
    }

    train_val = split_sets["train"] & split_sets["val"]
    train_test = split_sets["train"] & split_sets["test"]
    val_test = split_sets["val"] & split_sets["test"]

    total_leakage = (
        len(train_val)
        + len(train_test)
        + len(val_test)
    )

    report()
    report(dataset_type.upper())
    report(
        f"  TRAIN ∩ VAL : {len(train_val):,}"
    )
    report(
        f"  TRAIN ∩ TEST: {len(train_test):,}"
    )
    report(
        f"  VAL ∩ TEST  : {len(val_test):,}"
    )

    result = "PASS" if total_leakage == 0 else "FAIL"

    report(
        f"  RESULT: {result}"
    )

    leakage_rows.append({
        "dataset": dataset_type,
        "train_val_overlap": len(train_val),
        "train_test_overlap": len(train_test),
        "val_test_overlap": len(val_test),
        "total_cross_split_leakage": total_leakage,
        "result": result,
    })

leakage_summary = pd.DataFrame(leakage_rows)

leakage_summary.to_csv(
    os.path.join(AUDIT_DIR, "leakage_verification.csv"),
    index=False
)

separator()
report("4. TEACHER-STUDENT COMPOSITION OVERLAP BY SPLIT")
separator()

overlap_rows = []

for split in SPLITS:

    teacher_comps = set(
        data["teacher"][split][
            "composition_group_id"
        ].astype(str)
    )

    student_comps = set(
        data["student"][split][
            "composition_group_id"
        ].astype(str)
    )

    overlap = teacher_comps & student_comps

    overlap_rows.append({
        "split": split,
        "teacher_unique_compositions": len(teacher_comps),
        "student_unique_compositions": len(student_comps),
        "shared_compositions": len(overlap),
        "teacher_only_compositions": len(
            teacher_comps - student_comps
        ),
        "student_only_compositions": len(
            student_comps - teacher_comps
        ),
    })

    report()
    report(split.upper())
    report(
        f"  Teacher compositions: {len(teacher_comps):,}"
    )
    report(
        f"  Student compositions: {len(student_comps):,}"
    )
    report(
        f"  Shared compositions: {len(overlap):,}"
    )
    report(
        f"  Teacher-only: {len(teacher_comps - student_comps):,}"
    )
    report(
        f"  Student-only: {len(student_comps - teacher_comps):,}"
    )

overlap_summary = pd.DataFrame(overlap_rows)

overlap_summary.to_csv(
    os.path.join(
        AUDIT_DIR,
        "composition_overlap_by_split.csv"
    ),
    index=False
)

separator()
report("5. CROSS-DATASET SPLIT CONSISTENCY AUDIT")
separator()

all_teacher_split_map = {}
all_student_split_map = {}

for split in SPLITS:

    teacher_ids = data["teacher"][split][
        "composition_group_id"
    ].astype(str).unique()

    student_ids = data["student"][split][
        "composition_group_id"
    ].astype(str).unique()

    for comp in teacher_ids:
        all_teacher_split_map[comp] = split

    for comp in student_ids:
        all_student_split_map[comp] = split

shared_compositions = (
    set(all_teacher_split_map.keys())
    & set(all_student_split_map.keys())
)

cross_dataset_mismatches = []

for comp in shared_compositions:
    if (
        all_teacher_split_map[comp]
        != all_student_split_map[comp]
    ):
        cross_dataset_mismatches.append({
            "composition_group_id": comp,
            "teacher_split": all_teacher_split_map[comp],
            "student_split": all_student_split_map[comp],
        })

report(
    f"Shared teacher-student compositions: "
    f"{len(shared_compositions):,}"
)

report(
    f"Split membership mismatches: "
    f"{len(cross_dataset_mismatches):,}"
)

cross_result = (
    "PASS"
    if len(cross_dataset_mismatches) == 0
    else "FAIL"
)

report(
    f"RESULT: {cross_result}"
)

pd.DataFrame(
    cross_dataset_mismatches,
    columns=[
        "composition_group_id",
        "teacher_split",
        "student_split",
    ]
).to_csv(
    os.path.join(
        AUDIT_DIR,
        "cross_dataset_split_mismatches.csv"
    ),
    index=False
)

separator()
report("6. BANDGAP DISTRIBUTION AUDIT")
separator()

bandgap_rows = []

for dataset_type in ["teacher", "student"]:

    report()
    report(dataset_type.upper())

    for split in SPLITS:

        df = data[dataset_type][split]
        bandgap_col = get_bandgap_column(df)

        if bandgap_col is None:

            report(
                f"  {split.upper()}: "
                f"NO BANDGAP COLUMN FOUND"
            )

            continue

        values = pd.to_numeric(
            df[bandgap_col],
            errors="coerce"
        )

        valid = values.dropna()

        stats = {
            "dataset": dataset_type,
            "split": split,
            "bandgap_column": bandgap_col,
            "total_rows": len(df),
            "valid_bandgap_rows": len(valid),
            "missing_bandgap_rows": values.isna().sum(),
            "mean": valid.mean(),
            "median": valid.median(),
            "std": valid.std(),
            "min": valid.min(),
            "max": valid.max(),
            "q01": valid.quantile(0.01),
            "q05": valid.quantile(0.05),
            "q25": valid.quantile(0.25),
            "q75": valid.quantile(0.75),
            "q95": valid.quantile(0.95),
            "q99": valid.quantile(0.99),
            "negative_count": int((valid < 0).sum()),
            "zero_count": int((valid == 0).sum()),
            "positive_count": int((valid > 0).sum()),
        }

        bandgap_rows.append(stats)

        report()
        report(f"  {split.upper()}")

        report(
            f"    Column: {bandgap_col}"
        )

        report(
            f"    Valid values: {len(valid):,}"
        )

        report(
            f"    Missing values: "
            f"{values.isna().sum():,}"
        )

        report(
            f"    Mean: {valid.mean():.6f} eV"
        )

        report(
            f"    Median: {valid.median():.6f} eV"
        )

        report(
            f"    Std: {valid.std():.6f} eV"
        )

        report(
            f"    Range: "
            f"{valid.min():.6f} to "
            f"{valid.max():.6f} eV"
        )

        report(
            f"    Negative: "
            f"{int((valid < 0).sum()):,}"
        )

        report(
            f"    Zero: "
            f"{int((valid == 0).sum()):,}"
        )

        report(
            f"    Positive: "
            f"{int((valid > 0).sum()):,}"
        )

bandgap_summary = pd.DataFrame(bandgap_rows)

bandgap_summary.to_csv(
    os.path.join(
        AUDIT_DIR,
        "bandgap_distribution_summary.csv"
    ),
    index=False
)

separator()
report("7. STUDENT FIDELITY / TIER DISTRIBUTION AUDIT")
separator()

tier_rows = []

for split in SPLITS:

    df = data["student"][split]

    tier_col = (
        "tier"
        if "tier" in df.columns
        else None
    )

    fidelity_col = (
        "fidelity"
        if "fidelity" in df.columns
        else None
    )

    report()
    report(split.upper())

    if tier_col is not None:

        tier_counts = (
            df[tier_col]
            .astype(str)
            .value_counts()
            .sort_index()
        )

        report("  TIER DISTRIBUTION:")

        for tier, count in tier_counts.items():

            pct = count / len(df) * 100

            report(
                f"    {tier}: "
                f"{count:,} "
                f"({pct:.4f}%)"
            )

            tier_rows.append({
                "split": split,
                "category_type": "tier",
                "category": tier,
                "rows": count,
                "fraction_pct": pct,
            })

    if fidelity_col is not None:

        fidelity_counts = (
            df[fidelity_col]
            .astype(str)
            .value_counts()
            .sort_index()
        )

        report("  FIDELITY DISTRIBUTION:")

        for fidelity, count in fidelity_counts.items():

            pct = count / len(df) * 100

            report(
                f"    {fidelity}: "
                f"{count:,} "
                f"({pct:.4f}%)"
            )

            tier_rows.append({
                "split": split,
                "category_type": "fidelity",
                "category": fidelity,
                "rows": count,
                "fraction_pct": pct,
            })

tier_summary = pd.DataFrame(tier_rows)

tier_summary.to_csv(
    os.path.join(
        AUDIT_DIR,
        "tier_distribution_summary.csv"
    ),
    index=False
)

separator()
report("8. ELEMENT COVERAGE AUDIT")
separator()

element_sets = {
    "teacher": {},
    "student": {},
}

element_rows = []

for dataset_type in ["teacher", "student"]:

    report()
    report(dataset_type.upper())

    for split in SPLITS:

        df = data[dataset_type][split]

        unique_comps = (
            df[
                "composition_group_id"
            ]
            .astype(str)
            .drop_duplicates()
        )

        element_set = set()

        for formula in unique_comps:

            elements = get_elements_from_formula(
                formula
            )

            element_set.update(elements)

        element_sets[
            dataset_type
        ][split] = element_set

        element_rows.append({
            "dataset": dataset_type,
            "split": split,
            "unique_elements": len(element_set),
            "elements": ", ".join(
                sorted(element_set)
            ),
        })

        report(
            f"  {split.upper():5s}: "
            f"{len(element_set):,} unique elements"
        )

    train_elements = element_sets[
        dataset_type
    ]["train"]

    val_elements = element_sets[
        dataset_type
    ]["val"]

    test_elements = element_sets[
        dataset_type
    ]["test"]

    val_unseen = (
        val_elements - train_elements
    )

    test_unseen = (
        test_elements - train_elements
    )

    report()
    report(
        f"  Validation elements unseen in training: "
        f"{len(val_unseen):,}"
    )

    report(
        f"  Test elements unseen in training: "
        f"{len(test_unseen):,}"
    )

    report(
        "  Unseen validation elements: "
        + (
            ", ".join(sorted(val_unseen))
            if val_unseen
            else "None"
        )
    )

    report(
        "  Unseen test elements: "
        + (
            ", ".join(sorted(test_unseen))
            if test_unseen
            else "None"
        )
    )

element_summary = pd.DataFrame(element_rows)

element_summary.to_csv(
    os.path.join(
        AUDIT_DIR,
        "element_coverage_summary.csv"
    ),
    index=False
)

separator()
report("9. COMPOSITION MULTIPLICITY AUDIT")
separator()

multiplicity_rows = []

for dataset_type in ["teacher", "student"]:

    report()
    report(dataset_type.upper())

    for split in SPLITS:

        df = data[dataset_type][split]

        counts = (
            df[
                "composition_group_id"
            ]
            .astype(str)
            .value_counts()
        )

        multiplicity_rows.append({
            "dataset": dataset_type,
            "split": split,
            "rows": len(df),
            "unique_compositions": len(counts),
            "mean_rows_per_composition": counts.mean(),
            "median_rows_per_composition": counts.median(),
            "max_rows_for_one_composition": counts.max(),
            "single_record_compositions": int(
                (counts == 1).sum()
            ),
            "multi_record_compositions": int(
                (counts > 1).sum()
            ),
        })

        report()
        report(
            f"  {split.upper()}"
        )

        report(
            f"    Mean rows/composition: "
            f"{counts.mean():.4f}"
        )

        report(
            f"    Median rows/composition: "
            f"{counts.median():.4f}"
        )

        report(
            f"    Maximum rows/composition: "
            f"{counts.max():,}"
        )

        report(
            f"    Single-record compositions: "
            f"{int((counts == 1).sum()):,}"
        )

        report(
            f"    Multi-record compositions: "
            f"{int((counts > 1).sum()):,}"
        )

multiplicity_summary = pd.DataFrame(
    multiplicity_rows
)

multiplicity_summary.to_csv(
    os.path.join(
        AUDIT_DIR,
        "composition_multiplicity_summary.csv"
    ),
    index=False
)

separator()
report("10. FINAL AUDIT STATUS")
separator()

within_dataset_pass = (
    leakage_summary[
        "total_cross_split_leakage"
    ].sum()
    == 0
)

cross_dataset_pass = (
    len(cross_dataset_mismatches)
    == 0
)

overall_status = (
    "PASS"
    if (
        within_dataset_pass
        and cross_dataset_pass
    )
    else "FAIL"
)

report()
report(
    f"Within-dataset leakage check: "
    f"{'PASS' if within_dataset_pass else 'FAIL'}"
)

report(
    f"Teacher-student split consistency: "
    f"{'PASS' if cross_dataset_pass else 'FAIL'}"
)

report()
report(
    f"OVERALL FINAL SPLITS AUDIT: "
    f"{overall_status}"
)

separator()
report("WRITING FINAL TEXT REPORT")
separator()

report_path = os.path.join(
    AUDIT_DIR,
    "FINAL_SPLITS_AUDIT_REPORT.txt"
)

with open(report_path, "w") as f:
    f.write("\n".join(REPORT_LINES))

report(
    f"Final report written: {report_path}"
)

separator()
report("FINAL SPLITS AUDIT COMPLETE")
separator()

report()
report("OUTPUT FILES:")

for filename in sorted(os.listdir(AUDIT_DIR)):
    report(
        f"  {os.path.join(AUDIT_DIR, filename)}"
    )

separator()
