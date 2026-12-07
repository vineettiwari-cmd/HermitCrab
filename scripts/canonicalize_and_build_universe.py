import pandas as pd
from pathlib import Path
from pymatgen.core import Composition
import warnings

warnings.filterwarnings("ignore")

BASE_DIR = Path(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/")

TEACHER_FILE = (
    BASE_DIR
    / "data/teacher/UNIFIED_TIERED_TEACHER_DATASET_Final.csv"
)

STUDENT_FILE = (
    BASE_DIR
    / "data/composition/UNIFIED_STUDENT_DATASET.csv"
)

OUTPUT_DIR = BASE_DIR / "data/processed"

CANON_TEACHER_FILE = (
    OUTPUT_DIR
    / "canon_TEACHER.csv"
)

CANON_STUDENT_FILE = (
    OUTPUT_DIR
    / "canon_STUDENT.csv"
)

UNIVERSE_FILE = (
    OUTPUT_DIR
    / "GLOBAL_COMPOSITION_UNIVERSE.csv"
)

print("=" * 100)
print("STEP 1: CANONICALIZE TEACHER + STUDENT DATASETS")
print("BUILD GLOBAL COMPOSITION UNIVERSE")
print("=" * 100)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def canonical_formula(formula):
    """
    Convert a chemical composition into a deterministic reduced
    composition identifier.

    Examples:
        Fe2O3  -> Fe2O3
        Fe4O6  -> Fe2O3

    Returns None if the composition cannot be parsed.
    """

    if pd.isna(formula):
        return None

    try:

        formula = str(formula).strip()

        if formula == "":
            return None

        return Composition(
            formula
        ).reduced_formula

    except Exception:
        return None


def process_dataset(
    dataset_name,
    input_file,
    output_file
):

    print("\n" + "=" * 100)
    print(f"PROCESSING {dataset_name}")
    print("=" * 100)

    print(f"Input: {input_file}")

    if not input_file.exists():

        raise FileNotFoundError(
            f"Input file not found:\n{input_file}"
        )

    df = pd.read_csv(
        input_file,
        low_memory=False
    )

    print(
        f"Rows loaded: "
        f"{len(df):,}"
    )

    print(
        f"Columns loaded: "
        f"{len(df.columns):,}"
    )


    # ------------------------------------------------------------
    # FIND FORMULA COLUMN
    # ------------------------------------------------------------

    formula_candidates = [
        "formula",
        "formula_norm",
        "formula_reduced",
        "reduced_formula"
    ]

    formula_column = None

    for column in formula_candidates:

        if column in df.columns:

            formula_column = column
            break


    if formula_column is None:

        raise ValueError(
            f"{dataset_name} contains no recognized "
            f"formula column.\n"
            f"Columns available:\n"
            f"{list(df.columns)}"
        )


    print(
        f"Formula column selected: "
        f"{formula_column}"
    )


    # ------------------------------------------------------------
    # VALIDATE ORIGINAL FORMULAS
    # ------------------------------------------------------------

    missing_formula_before = (
        df[formula_column]
        .isna()
        .sum()
    )

    empty_formula_before = (
        df[formula_column]
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    print(
        f"Missing formulas before canonicalization: "
        f"{missing_formula_before:,}"
    )

    print(
        f"Empty formulas before canonicalization: "
        f"{empty_formula_before:,}"
    )


    # ------------------------------------------------------------
    # CREATE CANONICAL COMPOSITION GROUP ID
    # ------------------------------------------------------------

    print(
        "\nCanonicalizing compositions..."
    )

    df["composition_group_id"] = (
        df[formula_column]
        .apply(canonical_formula)
    )


    # ------------------------------------------------------------
    # CANONICALIZATION AUDIT
    # ------------------------------------------------------------

    failed_rows = (
        df["composition_group_id"]
        .isna()
        .sum()
    )

    successful_rows = (
        len(df)
        - failed_rows
    )

    unique_raw_formulas = (
        df[formula_column]
        .nunique(
            dropna=True
        )
    )

    unique_canonical_compositions = (
        df["composition_group_id"]
        .nunique(
            dropna=True
        )
    )


    print("\nCANONICALIZATION RESULTS")

    print(
        f"Rows successfully canonicalized: "
        f"{successful_rows:,}"
    )

    print(
        f"Rows failed canonicalization: "
        f"{failed_rows:,}"
    )

    print(
        f"Unique raw formulas: "
        f"{unique_raw_formulas:,}"
    )

    print(
        f"Unique canonical compositions: "
        f"{unique_canonical_compositions:,}"
    )


    # ------------------------------------------------------------
    # SHOW FAILURE EXAMPLES
    # ------------------------------------------------------------

    if failed_rows > 0:

        print(
            "\nWARNING: Formula canonicalization failures detected."
        )

        failure_examples = (
            df.loc[
                df["composition_group_id"].isna(),
                formula_column
            ]
            .drop_duplicates()
            .head(20)
            .tolist()
        )

        print(
            "First failure examples:"
        )

        for value in failure_examples:

            print(
                f"  {repr(value)}"
            )

    else:

        print(
            "\nFormula canonicalization: "
            "100% SUCCESS"
        )


    # ------------------------------------------------------------
    # COMPOSITION REDUCTION AUDIT
    # ------------------------------------------------------------

    raw_formula_string = (
        df[formula_column]
        .astype(str)
        .str.strip()
    )

    changed_representation = (
        (
            raw_formula_string
            != df["composition_group_id"].astype(str)
        )
        &
        df["composition_group_id"].notna()
    ).sum()

    print(
        f"Rows whose formula representation differs "
        f"from canonical composition ID: "
        f"{changed_representation:,}"
    )


    # ------------------------------------------------------------
    # DATASET TAG
    # ------------------------------------------------------------

    df["dataset_role"] = dataset_name


    # ------------------------------------------------------------
    # WRITE CANONICALIZED COPY
    # ------------------------------------------------------------

    print("\nWriting canonicalized dataset...")

    df.to_csv(
        output_file,
        index=False
    )

    print(
        f"Output: {output_file}"
    )

    print(
        f"Rows written: "
        f"{len(df):,}"
    )

    print(
        f"Columns written: "
        f"{len(df.columns):,}"
    )


    return df


# ==================================================================
# PROCESS TEACHER
# ==================================================================

teacher_df = process_dataset(
    dataset_name="TEACHER",
    input_file=TEACHER_FILE,
    output_file=CANON_TEACHER_FILE
)


# ==================================================================
# PROCESS STUDENT
# ==================================================================

student_df = process_dataset(
    dataset_name="STUDENT",
    input_file=STUDENT_FILE,
    output_file=CANON_STUDENT_FILE
)


# ==================================================================
# BUILD GLOBAL COMPOSITION UNIVERSE
# ==================================================================

print("\n" + "=" * 100)
print("BUILDING GLOBAL COMPOSITION UNIVERSE")
print("=" * 100)


teacher_compositions = set(
    teacher_df[
        "composition_group_id"
    ]
    .dropna()
    .unique()
)


student_compositions = set(
    student_df[
        "composition_group_id"
    ]
    .dropna()
    .unique()
)


global_compositions = (
    teacher_compositions
    | student_compositions
)


teacher_only = (
    teacher_compositions
    - student_compositions
)


student_only = (
    student_compositions
    - teacher_compositions
)


shared_compositions = (
    teacher_compositions
    & student_compositions
)


print(
    f"Teacher unique canonical compositions: "
    f"{len(teacher_compositions):,}"
)

print(
    f"Student unique canonical compositions: "
    f"{len(student_compositions):,}"
)

print(
    f"Shared teacher-student compositions: "
    f"{len(shared_compositions):,}"
)

print(
    f"Teacher-only compositions: "
    f"{len(teacher_only):,}"
)

print(
    f"Student-only compositions: "
    f"{len(student_only):,}"
)

print(
    f"GLOBAL UNIQUE COMPOSITIONS: "
    f"{len(global_compositions):,}"
)


# ==================================================================
# BUILD UNIVERSE DATAFRAME
# ==================================================================

universe = pd.DataFrame(
    {
        "composition_group_id":
        sorted(global_compositions)
    }
)


# Add provenance flags.

universe["present_in_teacher"] = (
    universe[
        "composition_group_id"
    ]
    .isin(teacher_compositions)
)


universe["present_in_student"] = (
    universe[
        "composition_group_id"
    ]
    .isin(student_compositions)
)


universe["present_in_both"] = (
    universe[
        "present_in_teacher"
    ]
    &
    universe[
        "present_in_student"
    ]
)


# ==================================================================
# VALIDATE UNIVERSE
# ==================================================================

print("\n" + "=" * 100)
print("GLOBAL UNIVERSE VALIDATION")
print("=" * 100)


if universe["composition_group_id"].isna().any():

    raise RuntimeError(
        "Global universe contains missing "
        "composition_group_id values."
    )


if universe[
    "composition_group_id"
].duplicated().any():

    duplicate_count = (
        universe[
            "composition_group_id"
        ]
        .duplicated()
        .sum()
    )

    raise RuntimeError(
        f"Global universe contains "
        f"{duplicate_count:,} duplicate compositions."
    )


expected_global_count = (
    len(global_compositions)
)


if len(universe) != expected_global_count:

    raise RuntimeError(
        "Global universe row count mismatch."
    )


print(
    f"Universe rows: "
    f"{len(universe):,}"
)

print(
    f"Duplicate compositions: "
    f"{universe['composition_group_id'].duplicated().sum():,}"
)

print(
    f"Missing composition IDs: "
    f"{universe['composition_group_id'].isna().sum():,}"
)


print("\nCOMPOSITION PRESENCE:")

print(
    f"Teacher only: "
    f"{(
        universe['present_in_teacher']
        &
        ~universe['present_in_student']
    ).sum():,}"
)

print(
    f"Student only: "
    f"{(
        ~universe['present_in_teacher']
        &
        universe['present_in_student']
    ).sum():,}"
)

print(
    f"Present in both: "
    f"{universe['present_in_both'].sum():,}"
)


# ==================================================================
# WRITE GLOBAL UNIVERSE
# ==================================================================

print("\n" + "=" * 100)
print("WRITING GLOBAL COMPOSITION UNIVERSE")
print("=" * 100)


universe.to_csv(
    UNIVERSE_FILE,
    index=False
)


print(
    f"Output: {UNIVERSE_FILE}"
)

print(
    f"Unique compositions written: "
    f"{len(universe):,}"
)


# ==================================================================
# FINAL SUMMARY
# ==================================================================

print("\n" + "=" * 100)
print("STEP 1 COMPLETE")
print("=" * 100)

print(
    f"Teacher records: "
    f"{len(teacher_df):,}"
)

print(
    f"Student records: "
    f"{len(student_df):,}"
)

print(
    f"Global composition universe: "
    f"{len(universe):,}"
)

print(
    f"\nTeacher canonicalized file:\n"
    f"{CANON_TEACHER_FILE}"
)

print(
    f"\nStudent canonicalized file:\n"
    f"{CANON_STUDENT_FILE}"
)

print(
    f"\nGlobal composition universe:\n"
    f"{UNIVERSE_FILE}"
)

print("=" * 100)
