import os
import json
import math
import re
from collections import Counter

import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[0]) + "/"

# IMPORTANT:
# Set this to the COPY you created, not the original unified dataset.
INPUT_FILE = os.path.join(
    BASE_DIR,
    "STANDARDIZED_TEACHER_DATA",
    "Master Datasheet",
    "UNIFIED_TIERED_TEACHER_DATASET (Copy).csv"
)

# Output is separate so the input copy is preserved as well.
OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "STANDARDIZED_TEACHER_DATA",
    "Master Datasheet",
    "UNIFIED_TIERED_TEACHER_DATASET_DT_FIXED.csv"
)


# =============================================================================
# CONSTANTS
# =============================================================================

# D = Deuterium = Hydrogen isotope
# T = Tritium = Hydrogen isotope
ISOTOPE_TO_HYDROGEN = {
    "D": "H",
    "T": "H",
}

HYDROGEN_ATOMIC_NUMBER = 1


# =============================================================================
# JSON HELPERS
# =============================================================================

def is_missing(value):
    """
    Robust missing-value check.
    """

    if value is None:
        return True

    if isinstance(value, float) and math.isnan(value):
        return True

    if isinstance(value, str):
        text = value.strip().lower()

        if text in {
            "",
            "nan",
            "none",
            "null",
            "na",
            "n/a",
        }:
            return True

    return False


def parse_json_list(value):
    """
    Parse a CSV cell containing a JSON/Python-like list.

    Returns:
        list on success
        None if missing
        original value if malformed
    """

    if is_missing(value):
        return None

    if isinstance(value, list):
        return value

    if not isinstance(value, str):
        return value

    text = value.strip()

    try:
        return json.loads(text)
    except Exception:
        return value


def dump_json(value):
    """
    Compact JSON serialization for CSV storage.
    """

    return json.dumps(
        value,
        separators=(",", ":"),
        ensure_ascii=False
    )


# =============================================================================
# ELEMENT NORMALIZATION
# =============================================================================

def normalize_element_symbol(element):
    """
    Convert D/T isotope notation to H.

    Examples:
        D -> H
        T -> H
        H -> H
        Ti -> Ti
    """

    if not isinstance(element, str):
        return element

    element = element.strip()

    if element in ISOTOPE_TO_HYDROGEN:
        return ISOTOPE_TO_HYDROGEN[element]

    return element


def normalize_elements_list(elements):
    """
    Normalize D/T inside an elements list.

    Returns:
        normalized_elements
        changed_count
        found_isotopes
    """

    changed_count = 0
    found_isotopes = []

    normalized = []

    for element in elements:

        if isinstance(element, str) and element.strip() in ISOTOPE_TO_HYDROGEN:

            original = element.strip()

            normalized.append(
                ISOTOPE_TO_HYDROGEN[original]
            )

            changed_count += 1
            found_isotopes.append(original)

        else:
            normalized.append(element)

    return normalized, changed_count, found_isotopes


# =============================================================================
# FORMULA NORMALIZATION
# =============================================================================

def normalize_formula(formula):
    """
    Convert isotope element tokens:

        D -> H
        T -> H

    while preserving legitimate element symbols.

    Examples:
        D2O   -> H2O
        TiD2  -> TiH2
        TD3   -> HH3 (chemically unusual, but token mapping is correct)
        TiO2  -> TiO2

    Returns:
        normalized_formula
        changed
    """

    if is_missing(formula):
        return formula, False

    if not isinstance(formula, str):
        return formula, False

    formula = formula.strip()

    # Match chemical-style element tokens.
    # Examples:
    # H, He, Ti, O, D, T
    tokens = re.findall(r"[A-Z][a-z]?", formula)

    if not tokens:
        return formula, False

    changed = False

    def replace_token(match):

        nonlocal changed

        token = match.group(0)

        if token in ISOTOPE_TO_HYDROGEN:

            changed = True

            return ISOTOPE_TO_HYDROGEN[token]

        return token

    normalized = re.sub(
        r"[A-Z][a-z]?",
        replace_token,
        formula
    )

    return normalized, changed


# =============================================================================
# FORMULA RECONSTRUCTION
# =============================================================================

def hill_formula_from_elements(elements):
    """
    Construct a basic canonical formula from an element list.

    Uses Hill ordering:
        C
        H
        alphabetical remaining elements

    Example:
        ["C", "H", "H", "O"] -> CH2O

    This is used ONLY when the formula is missing.
    """

    if not isinstance(elements, list):
        return None

    if len(elements) == 0:
        return None

    cleaned = []

    for element in elements:

        if not isinstance(element, str):
            return None

        element = normalize_element_symbol(element)

        if not element:
            return None

        cleaned.append(element)

    counts = Counter(cleaned)

    ordered = []

    # Hill convention
    if "C" in counts:
        ordered.append("C")

    if "H" in counts:
        ordered.append("H")

    for element in sorted(counts.keys()):

        if element in {"C", "H"}:
            continue

        ordered.append(element)

    formula_parts = []

    for element in ordered:

        count = counts[element]

        if count == 1:
            formula_parts.append(element)
        else:
            formula_parts.append(f"{element}{count}")

    return "".join(formula_parts)


# =============================================================================
# ATOMIC NUMBER REPAIR
# =============================================================================

def normalize_atomic_numbers(
    elements,
    atomic_numbers
):
    """
    Ensure D/T positions have atomic number 1.

    If elements contain H after normalization, this function repairs
    corresponding atomic numbers only when needed.

    Returns:
        normalized_atomic_numbers
        number_of_repairs
    """

    if not isinstance(elements, list):
        return atomic_numbers, 0

    if not isinstance(atomic_numbers, list):
        return atomic_numbers, 0

    if len(elements) != len(atomic_numbers):
        return atomic_numbers, 0

    repaired = 0
    result = list(atomic_numbers)

    for i, element in enumerate(elements):

        if element == "H":

            try:
                current = int(result[i])
            except Exception:
                current = None

            if current != HYDROGEN_ATOMIC_NUMBER:

                result[i] = HYDROGEN_ATOMIC_NUMBER
                repaired += 1

    return result, repaired


# =============================================================================
# ROW PROCESSING
# =============================================================================

def process_row(row):

    row_changed = False

    dt_elements_replaced = 0
    atomic_number_repairs = 0

    found_D = False
    found_T = False

    formula_reconstructed = False
    formula_changed = False
    reduced_formula_changed = False


    # -------------------------------------------------------------------------
    # ELEMENTS
    # -------------------------------------------------------------------------

    elements = None

    if "elements" in row.index:

        raw_elements = row["elements"]

        parsed_elements = parse_json_list(raw_elements)

        if isinstance(parsed_elements, list):

            normalized_elements, changed_count, found = (
                normalize_elements_list(parsed_elements)
            )

            elements = normalized_elements

            if changed_count > 0:

                row["elements"] = dump_json(
                    normalized_elements
                )

                row_changed = True

                dt_elements_replaced += changed_count

                if "D" in found:
                    found_D = True

                if "T" in found:
                    found_T = True

        else:
            elements = parsed_elements


    # -------------------------------------------------------------------------
    # ATOMIC NUMBERS
    # -------------------------------------------------------------------------

    if (
        elements is not None
        and "atomic_numbers" in row.index
    ):

        raw_atomic_numbers = row["atomic_numbers"]

        parsed_atomic_numbers = parse_json_list(
            raw_atomic_numbers
        )

        if isinstance(parsed_atomic_numbers, list):

            normalized_atomic_numbers, repairs = (
                normalize_atomic_numbers(
                    elements,
                    parsed_atomic_numbers
                )
            )

            if repairs > 0:

                row["atomic_numbers"] = dump_json(
                    normalized_atomic_numbers
                )

                row_changed = True
                atomic_number_repairs += repairs


    # -------------------------------------------------------------------------
    # FORMULA
    # -------------------------------------------------------------------------

    if "formula" in row.index:

        original_formula = row["formula"]

        # If formula missing, reconstruct from elements
        if is_missing(original_formula):

            reconstructed = hill_formula_from_elements(
                elements
            )

            if reconstructed is not None:

                row["formula"] = reconstructed

                row_changed = True
                formula_reconstructed = True

        else:

            normalized_formula, changed = (
                normalize_formula(original_formula)
            )

            if changed:

                row["formula"] = normalized_formula

                row_changed = True
                formula_changed = True

                if "D" in str(original_formula):
                    found_D = True

                if "T" in str(original_formula):
                    found_T = True


    # -------------------------------------------------------------------------
    # FORMULA_REDUCED
    # -------------------------------------------------------------------------

    if "formula_reduced" in row.index:

        original_formula_reduced = row[
            "formula_reduced"
        ]

        if not is_missing(original_formula_reduced):

            normalized_formula_reduced, changed = (
                normalize_formula(
                    original_formula_reduced
                )
            )

            if changed:

                row[
                    "formula_reduced"
                ] = normalized_formula_reduced

                row_changed = True
                reduced_formula_changed = True

                if "D" in str(original_formula_reduced):
                    found_D = True

                if "T" in str(original_formula_reduced):
                    found_T = True


    return (
        row,
        {
            "changed": row_changed,
            "dt_elements_replaced": dt_elements_replaced,
            "atomic_number_repairs": atomic_number_repairs,
            "found_D": found_D,
            "found_T": found_T,
            "formula_reconstructed": formula_reconstructed,
            "formula_changed": formula_changed,
            "reduced_formula_changed": reduced_formula_changed,
        }
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print("=" * 100)
    print("D/T ISOTOPE NORMALIZATION ON UNIFIED MASTER COPY")
    print("=" * 100)

    print()
    print("INPUT")
    print(INPUT_FILE)

    print()
    print("OUTPUT")
    print(OUTPUT_FILE)


    if not os.path.exists(INPUT_FILE):

        raise FileNotFoundError(
            f"\nInput file not found:\n{INPUT_FILE}\n\n"
            "Check the filename and path."
        )


    # =========================================================================
    # LOAD
    # =========================================================================

    print()
    print("=" * 100)
    print("LOADING MASTER DATASET")
    print("=" * 100)

    df = pd.read_csv(
        INPUT_FILE,
        low_memory=False
    )

    total_rows = len(df)

    print(f"Rows loaded: {total_rows:,}")
    print(f"Columns loaded: {len(df.columns):,}")

    print()
    print("Detected relevant columns:")

    for col in [
        "dataset",
        "source",
        "source_id",
        "formula",
        "formula_reduced",
        "elements",
        "atomic_numbers",
        "positions",
        "cell",
        "pbc",
        "tier",
    ]:

        print(
            f"{col}: "
            f"{'YES' if col in df.columns else 'NO'}"
        )


    # =========================================================================
    # PRE-AUDIT
    # =========================================================================

    print()
    print("=" * 100)
    print("PRE-FIX SCAN")
    print("=" * 100)

    pre_D_rows = 0
    pre_T_rows = 0
    pre_missing_formula = 0

    for _, row in df.iterrows():

        row_has_D = False
        row_has_T = False

        if "elements" in df.columns:

            elements = parse_json_list(
                row["elements"]
            )

            if isinstance(elements, list):

                if "D" in elements:
                    row_has_D = True

                if "T" in elements:
                    row_has_T = True

        for formula_column in [
            "formula",
            "formula_reduced"
        ]:

            if formula_column in df.columns:

                value = row[formula_column]

                if not is_missing(value):

                    tokens = re.findall(
                        r"[A-Z][a-z]?",
                        str(value)
                    )

                    if "D" in tokens:
                        row_has_D = True

                    if "T" in tokens:
                        row_has_T = True

        if row_has_D:
            pre_D_rows += 1

        if row_has_T:
            pre_T_rows += 1

    if "formula" in df.columns:

        pre_missing_formula = int(
            df["formula"].apply(
                is_missing
            ).sum()
        )

    print(f"Rows containing D before fix: {pre_D_rows:,}")
    print(f"Rows containing T before fix: {pre_T_rows:,}")
    print(
        f"Missing formulas before fix: "
        f"{pre_missing_formula:,}"
    )


    # =========================================================================
    # PROCESS
    # =========================================================================

    print()
    print("=" * 100)
    print("PROCESSING")
    print("=" * 100)

    rows_changed = 0

    total_dt_elements_replaced = 0
    total_atomic_number_repairs = 0

    rows_with_D = 0
    rows_with_T = 0

    formulas_reconstructed = 0
    formulas_changed = 0
    reduced_formulas_changed = 0


    processed_rows = []

    progress_interval = 5000

    for row_index, (_, row) in enumerate(
        df.iterrows(),
        start=1
    ):

        new_row, stats = process_row(
            row.copy()
        )

        processed_rows.append(
            new_row
        )

        if stats["changed"]:
            rows_changed += 1

        total_dt_elements_replaced += (
            stats["dt_elements_replaced"]
        )

        total_atomic_number_repairs += (
            stats["atomic_number_repairs"]
        )

        if stats["found_D"]:
            rows_with_D += 1

        if stats["found_T"]:
            rows_with_T += 1

        if stats["formula_reconstructed"]:
            formulas_reconstructed += 1

        if stats["formula_changed"]:
            formulas_changed += 1

        if stats["reduced_formula_changed"]:
            reduced_formulas_changed += 1


        if (
            row_index % progress_interval == 0
            or row_index == total_rows
        ):

            print(
                f"Processed {row_index:,}/{total_rows:,} | "
                f"changed={rows_changed:,} | "
                f"D/T replacements={total_dt_elements_replaced:,}"
            )


    # =========================================================================
    # REBUILD DATAFRAME
    # =========================================================================

    print()
    print("Rebuilding DataFrame...")

    fixed_df = pd.DataFrame(
        processed_rows
    )

    fixed_df = fixed_df[
        df.columns
    ]


    # =========================================================================
    # POST-FIX VALIDATION
    # =========================================================================

    print()
    print("=" * 100)
    print("POST-FIX VALIDATION")
    print("=" * 100)

    remaining_D_rows = 0
    remaining_T_rows = 0

    element_atomic_number_mismatch_rows = 0

    for _, row in fixed_df.iterrows():

        row_has_D = False
        row_has_T = False

        elements = None

        if "elements" in fixed_df.columns:

            elements = parse_json_list(
                row["elements"]
            )

            if isinstance(elements, list):

                if "D" in elements:
                    row_has_D = True

                if "T" in elements:
                    row_has_T = True


        for formula_column in [
            "formula",
            "formula_reduced"
        ]:

            if formula_column in fixed_df.columns:

                value = row[formula_column]

                if not is_missing(value):

                    tokens = re.findall(
                        r"[A-Z][a-z]?",
                        str(value)
                    )

                    if "D" in tokens:
                        row_has_D = True

                    if "T" in tokens:
                        row_has_T = True


        if row_has_D:
            remaining_D_rows += 1

        if row_has_T:
            remaining_T_rows += 1


        # Check H -> atomic number consistency
        if (
            isinstance(elements, list)
            and "atomic_numbers" in fixed_df.columns
        ):

            atomic_numbers = parse_json_list(
                row["atomic_numbers"]
            )

            if (
                isinstance(atomic_numbers, list)
                and len(elements)
                == len(atomic_numbers)
            ):

                mismatch = False

                for element, atomic_number in zip(
                    elements,
                    atomic_numbers
                ):

                    if element == "H":

                        try:
                            if int(atomic_number) != 1:
                                mismatch = True
                                break

                        except Exception:
                            mismatch = True
                            break

                if mismatch:
                    element_atomic_number_mismatch_rows += 1


    post_missing_formula = 0

    if "formula" in fixed_df.columns:

        post_missing_formula = int(
            fixed_df["formula"].apply(
                is_missing
            ).sum()
        )


    print(
        f"Rows still containing D: "
        f"{remaining_D_rows:,}"
    )

    print(
        f"Rows still containing T: "
        f"{remaining_T_rows:,}"
    )

    print(
        "Element/atomic-number mismatch rows: "
        f"{element_atomic_number_mismatch_rows:,}"
    )

    print(
        f"Missing formulas after fix: "
        f"{post_missing_formula:,}"
    )


    # =========================================================================
    # SAFETY CHECKS
    # =========================================================================

    if remaining_D_rows > 0:

        raise RuntimeError(
            f"Validation failed: "
            f"{remaining_D_rows} rows still contain D"
        )

    if remaining_T_rows > 0:

        raise RuntimeError(
            f"Validation failed: "
            f"{remaining_T_rows} rows still contain T"
        )

    if element_atomic_number_mismatch_rows > 0:

        raise RuntimeError(
            "Validation failed: element/atomic-number "
            f"mismatch in "
            f"{element_atomic_number_mismatch_rows} rows"
        )


    # =========================================================================
    # WRITE
    # =========================================================================

    print()
    print("=" * 100)
    print("WRITING FIXED MASTER DATASET")
    print("=" * 100)

    fixed_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    file_size_gb = (
        os.path.getsize(OUTPUT_FILE)
        / (1024 ** 3)
    )


    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================

    print()
    print("=" * 100)
    print("FINAL SUMMARY")
    print("=" * 100)

    print(
        f"Total rows: "
        f"{total_rows:,}"
    )

    print(
        f"Rows changed: "
        f"{rows_changed:,}"
    )

    print()

    print(
        f"Rows containing D before processing: "
        f"{pre_D_rows:,}"
    )

    print(
        f"Rows containing T before processing: "
        f"{pre_T_rows:,}"
    )

    print()

    print(
        f"Total D/T element replacements: "
        f"{total_dt_elements_replaced:,}"
    )

    print(
        f"Atomic-number repairs: "
        f"{total_atomic_number_repairs:,}"
    )

    print()

    print(
        f"Formula values normalized: "
        f"{formulas_changed:,}"
    )

    print(
        f"Reduced formula values normalized: "
        f"{reduced_formulas_changed:,}"
    )

    print(
        f"Missing formulas reconstructed: "
        f"{formulas_reconstructed:,}"
    )

    print()

    print(
        f"Missing formulas before: "
        f"{pre_missing_formula:,}"
    )

    print(
        f"Missing formulas after: "
        f"{post_missing_formula:,}"
    )

    print()

    print(
        f"Remaining D rows: "
        f"{remaining_D_rows:,}"
    )

    print(
        f"Remaining T rows: "
        f"{remaining_T_rows:,}"
    )

    print()

    print(
        f"Output file size: "
        f"{file_size_gb:.3f} GB"
    )

    print()

    print("OUTPUT:")
    print(OUTPUT_FILE)

    print()
    print("=" * 100)
    print("COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    main()
