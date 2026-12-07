# step2_global_composition_split.py

import os
import pandas as pd

RANDOM_SEED = 42

TRAIN_FRAC = 0.80
VAL_FRAC = 0.10
TEST_FRAC = 0.10

BASE_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/"

PROCESSED_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

SPLITS_DIR = os.path.join(
    BASE_DIR,
    "data",
    "splits"
)

os.makedirs(SPLITS_DIR, exist_ok=True)

assert abs(
    TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0
) < 1e-9


print("=" * 100)
print("STEP 2: DETERMINISTIC GLOBAL COMPOSITION-LEVEL TRAIN / VALIDATION / TEST SPLIT")
print("=" * 100)


# =============================================================================
# 1. LOAD GLOBAL COMPOSITION UNIVERSE
# =============================================================================

universe_path = os.path.join(
    PROCESSED_DIR,
    "GLOBAL_COMPOSITION_UNIVERSE.csv"
)

if not os.path.exists(universe_path):
    raise FileNotFoundError(
        f"Global composition universe not found:\n{universe_path}"
    )


print("\n" + "=" * 100)
print("LOADING GLOBAL COMPOSITION UNIVERSE")
print("=" * 100)


universe = pd.read_csv(
    universe_path,
    low_memory=False
)


if "composition_group_id" not in universe.columns:
    raise ValueError(
        "GLOBAL_COMPOSITION_UNIVERSE.csv does not contain "
        "'composition_group_id'"
    )


if universe["composition_group_id"].isna().any():
    raise ValueError(
        "Global composition universe contains missing composition_group_id values"
    )


if not universe["composition_group_id"].is_unique:
    duplicates = universe[
        universe["composition_group_id"].duplicated()
    ]

    raise ValueError(
        f"Global composition universe contains "
        f"{len(duplicates):,} duplicate compositions"
    )


print(f"Unique canonical compositions loaded: {len(universe):,}")


# =============================================================================
# 2. DETERMINISTIC SHUFFLE
# =============================================================================

print("\n" + "=" * 100)
print("CREATING DETERMINISTIC COMPOSITION SHUFFLE")
print("=" * 100)


shuffled = universe[
    "composition_group_id"
].sample(
    frac=1.0,
    random_state=RANDOM_SEED
).reset_index(
    drop=True
)


print(f"Random seed: {RANDOM_SEED}")


# =============================================================================
# 3. CALCULATE SPLIT SIZES
# =============================================================================

print("\n" + "=" * 100)
print("CALCULATING SPLIT SIZES")
print("=" * 100)


n_total = len(shuffled)

n_train = int(
    n_total * TRAIN_FRAC
)

n_val = int(
    n_total * VAL_FRAC
)

n_test = (
    n_total
    - n_train
    - n_val
)


print(f"Total compositions : {n_total:,}")
print(f"Train compositions : {n_train:,}")
print(f"Validation compositions : {n_val:,}")
print(f"Test compositions : {n_test:,}")


# =============================================================================
# 4. CREATE GLOBAL SPLIT ASSIGNMENT
# =============================================================================

print("\n" + "=" * 100)
print("CREATING GLOBAL SPLIT ASSIGNMENT")
print("=" * 100)


split_labels = (
    ["train"] * n_train
    + ["val"] * n_val
    + ["test"] * n_test
)


split_assignment = pd.DataFrame(
    {
        "composition_group_id": shuffled,
        "split": split_labels
    }
)


# =============================================================================
# 5. GLOBAL SPLIT VALIDATION
# =============================================================================

print("\n" + "=" * 100)
print("VALIDATING GLOBAL SPLIT ASSIGNMENT")
print("=" * 100)


if len(split_assignment) != n_total:
    raise RuntimeError(
        "Split assignment row count does not match global universe"
    )


if not split_assignment[
    "composition_group_id"
].is_unique:
    raise RuntimeError(
        "A composition appears more than once in global split assignment"
    )


if split_assignment[
    "composition_group_id"
].isna().any():
    raise RuntimeError(
        "Split assignment contains missing composition IDs"
    )


if split_assignment[
    "split"
].isna().any():
    raise RuntimeError(
        "Split assignment contains missing split labels"
    )


print("\nGLOBAL SPLIT DISTRIBUTION:")

print(
    split_assignment[
        "split"
    ].value_counts()
)


print("\nGLOBAL SPLIT PERCENTAGES:")

print(
    (
        split_assignment[
            "split"
        ].value_counts(
            normalize=True
        ) * 100
    ).round(
        4
    )
)


# =============================================================================
# 6. SAVE GLOBAL SPLIT ASSIGNMENT
# =============================================================================

split_path = os.path.join(
    SPLITS_DIR,
    "GLOBAL_COMPOSITION_SPLITS.csv"
)


split_assignment.to_csv(
    split_path,
    index=False
)


print("\nGlobal split assignment written:")

print(split_path)


# =============================================================================
# 7. APPLY GLOBAL SPLIT TO DATASET
# =============================================================================

def apply_split(
    canon_file,
    output_prefix
):

    print("\n" + "=" * 100)
    print(f"APPLYING GLOBAL SPLIT TO {output_prefix.upper()}")
    print("=" * 100)


    input_path = os.path.join(
        PROCESSED_DIR,
        canon_file
    )


    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Canonicalized dataset not found:\n{input_path}"
        )


    df = pd.read_csv(
        input_path,
        low_memory=False
    )


    print(f"Input rows: {len(df):,}")


    if "composition_group_id" not in df.columns:
        raise ValueError(
            f"{canon_file} does not contain composition_group_id"
        )


    if df[
        "composition_group_id"
    ].isna().any():

        missing = df[
            "composition_group_id"
        ].isna().sum()

        raise ValueError(
            f"{canon_file} contains "
            f"{missing:,} missing composition_group_id values"
        )


    print(
        "Unique canonical compositions: "
        f"{df['composition_group_id'].nunique():,}"
    )


    merged = df.merge(
        split_assignment,
        on="composition_group_id",
        how="left",
        validate="many_to_one"
    )


    unmatched = merged[
        "split"
    ].isna().sum()


    if unmatched > 0:

        unmatched_examples = (
            merged.loc[
                merged["split"].isna(),
                "composition_group_id"
            ]
            .drop_duplicates()
            .head(20)
            .tolist()
        )

        raise ValueError(
            f"{canon_file} contains "
            f"{unmatched:,} rows whose composition_group_id "
            f"is absent from GLOBAL_COMPOSITION_UNIVERSE.\n"
            f"Examples: {unmatched_examples}"
        )


    print(
        "All rows successfully matched to "
        "the global split assignment"
    )


    split_rows = {}


    for split_name in [
        "train",
        "val",
        "test"
    ]:

        subset = merged[
            merged[
                "split"
            ] == split_name
        ].copy()


        out_path = os.path.join(
            SPLITS_DIR,
            f"{output_prefix}_{split_name}.csv"
        )


        subset.to_csv(
            out_path,
            index=False
        )


        split_rows[
            split_name
        ] = len(subset)


        unique_compositions = subset[
            "composition_group_id"
        ].nunique()


        print(
            f"\n{split_name.upper()}"
        )

        print(
            f"Rows: {len(subset):,}"
        )

        print(
            f"Unique compositions: "
            f"{unique_compositions:,}"
        )

        print(
            f"Output: {out_path}"
        )


    total_written = sum(
        split_rows.values()
    )


    if total_written != len(df):
        raise RuntimeError(
            f"{canon_file}: row count mismatch after splitting. "
            f"Input={len(df):,}, "
            f"Output={total_written:,}"
        )


    print(
        "\nRow conservation check: PASSED"
    )


# =============================================================================
# 8. APPLY TO TEACHER
# =============================================================================

apply_split(
    "canon_TEACHER.csv",
    "teacher"
)


# =============================================================================
# 9. APPLY TO STUDENT
# =============================================================================

apply_split(
    "canon_STUDENT.csv",
    "student"
)


# =============================================================================
# 10. WITHIN-DATASET LEAKAGE AUDIT
# =============================================================================

print("\n" + "=" * 100)
print("WITHIN-DATASET COMPOSITION LEAKAGE AUDIT")
print("=" * 100)


for dataset_name in [
    "teacher",
    "student"
]:

    frames = []


    for split_name in [
        "train",
        "val",
        "test"
    ]:

        path = os.path.join(
            SPLITS_DIR,
            f"{dataset_name}_{split_name}.csv"
        )


        df = pd.read_csv(
            path,
            low_memory=False
        )


        frames.append(
            df[
                [
                    "composition_group_id",
                    "split"
                ]
            ]
        )


    combined = pd.concat(
        frames,
        ignore_index=True
    )


    composition_split_counts = (
        combined.groupby(
            "composition_group_id"
        )[
            "split"
        ]
        .nunique()
    )


    leaking = composition_split_counts[
        composition_split_counts > 1
    ]


    if len(leaking) > 0:

        examples = (
            leaking
            .head(20)
            .index
            .tolist()
        )

        raise RuntimeError(
            f"{dataset_name.upper()} LEAKAGE DETECTED: "
            f"{len(leaking):,} compositions occur in "
            f"more than one split.\n"
            f"Examples: {examples}"
        )


    print(
        f"{dataset_name.upper()}: PASSED — "
        f"no composition crosses split boundaries"
    )


# =============================================================================
# 11. CROSS-DATASET SPLIT CONSISTENCY AUDIT
# =============================================================================

print("\n" + "=" * 100)
print("TEACHER-STUDENT CROSS-DATASET SPLIT CONSISTENCY AUDIT")
print("=" * 100)


teacher_records = []


for split_name in [
    "train",
    "val",
    "test"
]:

    path = os.path.join(
        SPLITS_DIR,
        f"teacher_{split_name}.csv"
    )


    df = pd.read_csv(
        path,
        low_memory=False
    )


    teacher_records.append(
        df[
            [
                "composition_group_id",
                "split"
            ]
        ]
        .drop_duplicates()
    )


teacher_map = pd.concat(
    teacher_records,
    ignore_index=True
)


student_records = []


for split_name in [
    "train",
    "val",
    "test"
]:

    path = os.path.join(
        SPLITS_DIR,
        f"student_{split_name}.csv"
    )


    df = pd.read_csv(
        path,
        low_memory=False
    )


    student_records.append(
        df[
            [
                "composition_group_id",
                "split"
            ]
        ]
        .drop_duplicates()
    )


student_map = pd.concat(
    student_records,
    ignore_index=True
)


overlap = teacher_map.merge(
    student_map,
    on="composition_group_id",
    suffixes=(
        "_teacher",
        "_student"
    )
)


print(
    f"Shared teacher-student compositions audited: "
    f"{len(overlap):,}"
)


mismatches = overlap[
    overlap[
        "split_teacher"
    ]
    !=
    overlap[
        "split_student"
    ]
]


if len(mismatches) > 0:

    print(
        mismatches.head(20)
    )

    raise RuntimeError(
        f"CROSS-DATASET SPLIT LEAKAGE DETECTED: "
        f"{len(mismatches):,} shared compositions "
        f"have different split assignments"
    )


print(
    "CROSS-DATASET CONSISTENCY: PASSED — "
    "every shared composition has identical split assignment"
)


# =============================================================================
# 12. FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 100)
print("STEP 2 COMPLETE")
print("=" * 100)


print(
    f"Random seed: {RANDOM_SEED}"
)

print(
    f"Global compositions: {n_total:,}"
)

print(
    f"Train compositions: {n_train:,}"
)

print(
    f"Validation compositions: {n_val:,}"
)

print(
    f"Test compositions: {n_test:,}"
)


print("\nOUTPUT DIRECTORY:")

print(
    SPLITS_DIR
)


print("\nFILES CREATED:")

print(
    "GLOBAL_COMPOSITION_SPLITS.csv"
)

print(
    "teacher_train.csv"
)

print(
    "teacher_val.csv"
)

print(
    "teacher_test.csv"
)

print(
    "student_train.csv"
)

print(
    "student_val.csv"
)

print(
    "student_test.csv"
)


print("\n" + "=" * 100)
print("ALL LEAKAGE CHECKS PASSED")
print("=" * 100)
