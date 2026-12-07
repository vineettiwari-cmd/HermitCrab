# global_composition_splits.py

import os
import pandas as pd
import numpy as np

# ==============================================================================
# STEP 2: DETERMINISTIC GLOBAL COMPOSITION-LEVEL 80 / 10 / 10 SPLIT
#
# IMPORTANT:
# 1. A single global composition universe is split.
# 2. The SAME composition assignment is applied to teacher and student datasets.
# 3. Canonical composition IDs are never allowed to cross train/val/test.
# 4. keep_default_na=False preserves the legitimate composition string "NaN"
#    (sodium + nitrogen) instead of interpreting it as missing data.
# 5. Source canonical datasets and global universe are NEVER modified.
# ==============================================================================

RANDOM_SEED = 42

TRAIN_FRAC = 0.80
VAL_FRAC = 0.10
TEST_FRAC = 0.10

BASE_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/"

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")

UNIVERSE_FILE = os.path.join(
    PROCESSED_DIR,
    "GLOBAL_COMPOSITION_UNIVERSE.csv"
)

TEACHER_FILE = os.path.join(
    PROCESSED_DIR,
    "canon_TEACHER.csv"
)

STUDENT_FILE = os.path.join(
    PROCESSED_DIR,
    "canon_STUDENT.csv"
)

os.makedirs(SPLITS_DIR, exist_ok=True)

assert abs(
    TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0
) < 1e-12


# ==============================================================================
# HELPER: SAFE CSV LOADING
# ==============================================================================

def read_csv_preserve_compositions(path):
    """
    Reads CSV while preserving literal strings such as 'NaN'
    as valid composition identifiers.
    """
    return pd.read_csv(
        path,
        low_memory=False,
        keep_default_na=False
    )


# ==============================================================================
# STEP 1: LOAD AND VALIDATE GLOBAL COMPOSITION UNIVERSE
# ==============================================================================

print("=" * 100)
print("STEP 2: DETERMINISTIC GLOBAL COMPOSITION-LEVEL TRAIN / VALIDATION / TEST SPLIT")
print("=" * 100)

print("\n" + "=" * 100)
print("LOADING GLOBAL COMPOSITION UNIVERSE")
print("=" * 100)

if not os.path.exists(UNIVERSE_FILE):
    raise FileNotFoundError(
        f"Global composition universe not found:\n{UNIVERSE_FILE}"
    )

universe = read_csv_preserve_compositions(UNIVERSE_FILE)

print(f"Path: {UNIVERSE_FILE}")
print(f"Rows loaded: {len(universe):,}")
print(f"Columns loaded: {len(universe.columns)}")
print(f"Columns: {list(universe.columns)}")

if "composition_group_id" not in universe.columns:
    raise ValueError(
        "GLOBAL_COMPOSITION_UNIVERSE.csv does not contain "
        "'composition_group_id'"
    )

# Convert to string safely while preserving literal "NaN"
universe["composition_group_id"] = (
    universe["composition_group_id"]
    .astype(str)
    .str.strip()
)

# Check for truly empty IDs
empty_ids = (
    universe["composition_group_id"]
    .eq("")
    .sum()
)

if empty_ids > 0:
    raise ValueError(
        f"Global composition universe contains "
        f"{empty_ids:,} truly empty composition_group_id values"
    )

# Check duplicates
duplicate_ids = (
    universe["composition_group_id"]
    .duplicated()
    .sum()
)

if duplicate_ids > 0:
    raise ValueError(
        f"Global composition universe contains "
        f"{duplicate_ids:,} duplicate composition_group_id values"
    )

print(f"Unique composition IDs: {universe['composition_group_id'].nunique():,}")
print(f"Truly empty composition IDs: {empty_ids:,}")
print(f"Duplicate composition IDs: {duplicate_ids:,}")

literal_nan_count = (
    universe["composition_group_id"]
    .eq("NaN")
    .sum()
)

print(f"Valid literal composition 'NaN' entries: {literal_nan_count:,}")

if literal_nan_count > 0:
    print("Literal 'NaN' composition preserved correctly.")


# ==============================================================================
# STEP 2: DETERMINISTICALLY SHUFFLE GLOBAL COMPOSITION UNIVERSE
# ==============================================================================

print("\n" + "=" * 100)
print("CREATING DETERMINISTIC GLOBAL COMPOSITION ASSIGNMENT")
print("=" * 100)

print(f"Random seed: {RANDOM_SEED}")
print(
    f"Target split fractions: "
    f"TRAIN={TRAIN_FRAC:.0%}, "
    f"VALIDATION={VAL_FRAC:.0%}, "
    f"TEST={TEST_FRAC:.0%}"
)

shuffled = (
    universe["composition_group_id"]
    .sample(
        frac=1.0,
        random_state=RANDOM_SEED
    )
    .reset_index(drop=True)
)

n_total = len(shuffled)

n_train = int(n_total * TRAIN_FRAC)
n_val = int(n_total * VAL_FRAC)
n_test = n_total - n_train - n_val

print(f"\nTotal unique compositions: {n_total:,}")
print(f"Train compositions: {n_train:,}")
print(f"Validation compositions: {n_val:,}")
print(f"Test compositions: {n_test:,}")

split_labels = (
    ["train"] * n_train
    + ["val"] * n_val
    + ["test"] * n_test
)

split_assignment = pd.DataFrame({
    "composition_group_id": shuffled,
    "split": split_labels
})


# ==============================================================================
# STEP 3: VALIDATE GLOBAL ASSIGNMENT
# ==============================================================================

print("\n" + "=" * 100)
print("VALIDATING GLOBAL SPLIT ASSIGNMENT")
print("=" * 100)

if len(split_assignment) != n_total:
    raise RuntimeError(
        "Split assignment row count does not match global universe"
    )

if not split_assignment["composition_group_id"].is_unique:
    raise RuntimeError(
        "A composition_group_id appears more than once "
        "in the global split assignment"
    )

if split_assignment["split"].isna().any():
    raise RuntimeError(
        "One or more compositions have no split assignment"
    )

print("Every global composition assigned exactly once.")

print("\nSPLIT DISTRIBUTION:")

split_counts = (
    split_assignment["split"]
    .value_counts()
    .reindex(["train", "val", "test"])
)

for split_name, count in split_counts.items():
    pct = 100 * count / n_total
    print(
        f"{split_name.upper():<10} "
        f"{count:>10,} compositions "
        f"({pct:6.3f}%)"
    )

assignment_path = os.path.join(
    SPLITS_DIR,
    "GLOBAL_COMPOSITION_SPLITS.csv"
)

split_assignment.to_csv(
    assignment_path,
    index=False
)

print("\nGlobal composition assignment written:")
print(assignment_path)


# ==============================================================================
# STEP 4: APPLY GLOBAL SPLIT TO A CANONICAL DATASET
# ==============================================================================

def apply_global_split(
    input_file,
    dataset_name,
    output_prefix
):

    print("\n" + "=" * 100)
    print(f"APPLYING GLOBAL SPLIT TO {dataset_name}")
    print("=" * 100)

    if not os.path.exists(input_file):
        raise FileNotFoundError(
            f"{dataset_name} file not found:\n{input_file}"
        )

    df = read_csv_preserve_compositions(input_file)

    print(f"Input: {input_file}")
    print(f"Rows loaded: {len(df):,}")
    print(f"Columns loaded: {len(df.columns)}")

    if "composition_group_id" not in df.columns:
        raise ValueError(
            f"{dataset_name} does not contain "
            f"'composition_group_id'"
        )

    df["composition_group_id"] = (
        df["composition_group_id"]
        .astype(str)
        .str.strip()
    )

    empty_ids = (
        df["composition_group_id"]
        .eq("")
        .sum()
    )

    if empty_ids > 0:
        raise ValueError(
            f"{dataset_name} contains {empty_ids:,} "
            f"truly empty composition_group_id values"
        )

    literal_nan_count = (
        df["composition_group_id"]
        .eq("NaN")
        .sum()
    )

    print(
        f"Valid literal composition 'NaN' rows: "
        f"{literal_nan_count:,}"
    )

    before_rows = len(df)

    df = df.merge(
        split_assignment,
        on="composition_group_id",
        how="left",
        validate="many_to_one"
    )

    unmatched = (
        df["split"]
        .eq("")
        .sum()
        +
        df["split"]
        .isna()
        .sum()
    )

    if unmatched > 0:

        unmatched_examples = (
            df.loc[
                df["split"].isna()
                | df["split"].eq(""),
                "composition_group_id"
            ]
            .drop_duplicates()
            .head(20)
            .tolist()
        )

        raise RuntimeError(
            f"{dataset_name}: {unmatched:,} rows have no global "
            f"split assignment.\n"
            f"Example unmatched compositions:\n"
            f"{unmatched_examples}"
        )

    if len(df) != before_rows:
        raise RuntimeError(
            f"{dataset_name}: row count changed during split merge"
        )

    print("\nALL DATASET ROWS MATCHED TO GLOBAL SPLIT ASSIGNMENT.")

    output_paths = {}

    for split_name in ["train", "val", "test"]:

        subset = (
            df[df["split"] == split_name]
            .drop(columns=["split"])
            .copy()
        )

        output_path = os.path.join(
            SPLITS_DIR,
            f"{output_prefix}_{split_name}.csv"
        )

        subset.to_csv(
            output_path,
            index=False
        )

        output_paths[split_name] = output_path

        n_rows = len(subset)
        n_compositions = (
            subset["composition_group_id"]
            .nunique()
        )

        print(
            f"\n{split_name.upper()}"
        )
        print(
            f"  Rows: {n_rows:,}"
        )
        print(
            f"  Unique compositions: {n_compositions:,}"
        )
        print(
            f"  Output: {output_path}"
        )

    return output_paths


# ==============================================================================
# STEP 5: APPLY TO TEACHER
# ==============================================================================

teacher_paths = apply_global_split(
    input_file=TEACHER_FILE,
    dataset_name="TEACHER",
    output_prefix="teacher"
)


# ==============================================================================
# STEP 6: APPLY TO STUDENT
# ==============================================================================

student_paths = apply_global_split(
    input_file=STUDENT_FILE,
    dataset_name="STUDENT",
    output_prefix="student"
)


# ==============================================================================
# STEP 7: WITHIN-DATASET LEAKAGE VERIFICATION
# ==============================================================================

print("\n" + "=" * 100)
print("WITHIN-DATASET LEAKAGE VERIFICATION")
print("=" * 100)

def verify_within_dataset(
    dataset_name,
    paths
):

    print(f"\n{dataset_name}")

    split_sets = {}

    for split_name, path in paths.items():

        df = read_csv_preserve_compositions(path)

        comp_set = set(
            df["composition_group_id"]
            .astype(str)
            .str.strip()
            .unique()
        )

        split_sets[split_name] = comp_set

        print(
            f"  {split_name.upper():<10}: "
            f"{len(comp_set):,} unique compositions"
        )

    train_val = (
        split_sets["train"]
        & split_sets["val"]
    )

    train_test = (
        split_sets["train"]
        & split_sets["test"]
    )

    val_test = (
        split_sets["val"]
        & split_sets["test"]
    )

    leakage_total = (
        len(train_val)
        + len(train_test)
        + len(val_test)
    )

    if leakage_total > 0:

        raise RuntimeError(
            f"{dataset_name} LEAKAGE DETECTED:\n"
            f"train-val overlap = {len(train_val):,}\n"
            f"train-test overlap = {len(train_test):,}\n"
            f"val-test overlap = {len(val_test):,}"
        )

    print(
        f"  RESULT: PASS -- no composition crosses "
        f"train/validation/test"
    )

    return split_sets


teacher_sets = verify_within_dataset(
    "TEACHER",
    teacher_paths
)

student_sets = verify_within_dataset(
    "STUDENT",
    student_paths
)


# ==============================================================================
# STEP 8: CROSS-DATASET TEACHER-STUDENT LEAKAGE VERIFICATION
# ==============================================================================

print("\n" + "=" * 100)
print("TEACHER-STUDENT CROSS-DATASET SPLIT CONSISTENCY")
print("=" * 100)

# Same compositions may exist in both datasets.
# They MUST have the SAME split assignment.

all_teacher = (
    teacher_sets["train"]
    | teacher_sets["val"]
    | teacher_sets["test"]
)

all_student = (
    student_sets["train"]
    | student_sets["val"]
    | student_sets["test"]
)

shared_compositions = (
    all_teacher
    & all_student
)

print(
    f"Shared teacher-student compositions: "
    f"{len(shared_compositions):,}"
)

cross_split_errors = []

for composition_id in shared_compositions:

    teacher_split = None
    student_split = None

    for split_name in ["train", "val", "test"]:

        if composition_id in teacher_sets[split_name]:
            teacher_split = split_name

        if composition_id in student_sets[split_name]:
            student_split = split_name

    if teacher_split != student_split:

        cross_split_errors.append(
            (
                composition_id,
                teacher_split,
                student_split
            )
        )

if len(cross_split_errors) > 0:

    print(
        f"\nCROSS-DATASET LEAKAGE ERRORS: "
        f"{len(cross_split_errors):,}"
    )

    print(
        "Examples:"
    )

    for error in cross_split_errors[:20]:
        print(error)

    raise RuntimeError(
        "Teacher-student split inconsistency detected"
    )

print(
    "RESULT: PASS -- every shared teacher-student "
    "composition has identical split membership"
)


# ==============================================================================
# STEP 9: FINAL SUMMARY
# ==============================================================================

print("\n" + "=" * 100)
print("FINAL SPLIT SUMMARY")
print("=" * 100)

print(
    f"\nGlobal composition universe: "
    f"{n_total:,}"
)

print(
    f"TRAIN: {n_train:,} compositions "
    f"({100 * n_train / n_total:.3f}%)"
)

print(
    f"VALIDATION: {n_val:,} compositions "
    f"({100 * n_val / n_total:.3f}%)"
)

print(
    f"TEST: {n_test:,} compositions "
    f"({100 * n_test / n_total:.3f}%)"
)

print(
    f"\nTeacher rows: "
    f"{sum(len(read_csv_preserve_compositions(p)) for p in teacher_paths.values()):,}"
)

print(
    f"Student rows: "
    f"{sum(len(read_csv_preserve_compositions(p)) for p in student_paths.values()):,}"
)

print("\nOUTPUT FILES:")

print(f"\n1. {assignment_path}")

for split_name in ["train", "val", "test"]:

    print(
        f"2. {teacher_paths[split_name]}"
    )

for split_name in ["train", "val", "test"]:

    print(
        f"3. {student_paths[split_name]}"
    )

print("\n" + "=" * 100)
print("STEP 2 COMPLETE")
print("GLOBAL COMPOSITION-LEVEL SPLITS SUCCESSFULLY CREATED")
print("NO CANONICAL SOURCE FILES WERE MODIFIED")
print("NO COMPOSITION LEAKAGE DETECTED")
print("=" * 100)
