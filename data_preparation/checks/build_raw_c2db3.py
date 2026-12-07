#!/usr/bin/env python3

import csv
import json
import re
from collections import Counter
from pathlib import Path


# ==============================================================================
# CONFIGURATION
# ==============================================================================

BASE_DIR = Path.home() / "material_discovery_raw_structures"

C2DB_DIR = BASE_DIR / "C2DB"
MATERIALS_ROOT = C2DB_DIR / "materials"

OUTPUT_DIR = BASE_DIR / "C2DB_raw"
OUTPUT_CSV = OUTPUT_DIR / "RAW_C2DB.csv"
AUDIT_CSV = OUTPUT_DIR / "RAW_C2DB_AUDIT.csv"


# ==============================================================================
# PERIODIC TABLE
# ==============================================================================

ELEMENTS = [
    None,
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se",
    "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru",
    "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te",
    "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm",
    "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au",
    "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu",
    "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No",
    "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg",
    "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"
]


# ==============================================================================
# JSON HELPERS
# ==============================================================================

def load_json(path):
    """
    Safely load a JSON file.

    Returns:
        data, error
    """

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f), None

    except Exception as e:
        return None, str(e)


def to_json_string(value):
    """
    Convert an arbitrary Python object into a compact JSON string.
    """

    if value is None:
        return ""

    try:
        return json.dumps(
            value,
            separators=(",", ":"),
            ensure_ascii=False
        )

    except Exception:
        return ""


def safe_float(value):
    """
    Convert a value to float if possible.
    """

    if value is None:
        return ""

    try:
        return float(value)

    except Exception:
        return ""


def safe_int(value):
    """
    Convert a value to int if possible.
    """

    if value is None:
        return ""

    try:
        return int(value)

    except Exception:
        return ""


# ==============================================================================
# CHEMISTRY HELPERS
# ==============================================================================

def atomic_number_to_symbol(z):
    """
    Convert atomic number to element symbol.
    """

    try:

        z = int(z)

        if z <= 0:
            return None

        if z >= len(ELEMENTS):
            return None

        return ELEMENTS[z]

    except Exception:
        return None


def formula_from_atomic_numbers(numbers):
    """
    Construct a simple Hill-like formula from atomic numbers.

    This is used only as a fallback.
    The source directory formula is preferred.
    """

    symbols = []

    for z in numbers:

        symbol = atomic_number_to_symbol(z)

        if symbol is None:
            return ""

        symbols.append(symbol)

    counts = Counter(symbols)

    ordered = []

    if "C" in counts:
        ordered.append("C")

        if "H" in counts:
            ordered.append("H")

        remaining = sorted(
            x for x in counts
            if x not in {"C", "H"}
        )

        ordered.extend(remaining)

    else:
        ordered = sorted(counts.keys())

    parts = []

    for symbol in ordered:

        count = counts[symbol]

        if count == 1:
            parts.append(symbol)
        else:
            parts.append(f"{symbol}{count}")

    return "".join(parts)


# ==============================================================================
# C2DB STRUCTURE PARSER
# ==============================================================================

def parse_c2db_structure(structure_path):
    """
    Parse a C2DB structure.json.

    Expected raw format:

    {
        "1": {
            "numbers": [...],
            "positions": [...],
            "cell": [...],
            "pbc": [...],
            ...
        }
    }

    Returns:

        normalized_structure,
        calculation_variant,
        error
    """

    raw, error = load_json(structure_path)

    if error is not None:
        return None, "", f"JSON_LOAD_ERROR: {error}"

    if not isinstance(raw, dict):
        return None, "", "TOP_LEVEL_NOT_DICT"

    if len(raw) == 0:
        return None, "", "EMPTY_STRUCTURE_FILE"

    valid_variants = []

    for variant_key, variant_data in raw.items():

        if not isinstance(variant_data, dict):
            continue

        numbers = variant_data.get("numbers")
        positions = variant_data.get("positions")
        cell = variant_data.get("cell")
        pbc = variant_data.get("pbc")

        if (
            isinstance(numbers, list)
            and isinstance(positions, list)
            and isinstance(cell, list)
            and isinstance(pbc, list)
        ):

            valid_variants.append(
                (
                    str(variant_key),
                    variant_data
                )
            )

    if not valid_variants:
        return None, "", "NO_VALID_NESTED_STRUCTURE"

    # Prefer calculation variant "1".
    valid_variants.sort(
        key=lambda item: (
            0 if item[0] == "1" else 1,
            item[0]
        )
    )

    calculation_variant, structure = valid_variants[0]

    numbers = structure.get("numbers")
    positions = structure.get("positions")
    cell = structure.get("cell")
    pbc = structure.get("pbc")

    # --------------------------------------------------------------------------
    # VALIDATE ATOMIC NUMBERS
    # --------------------------------------------------------------------------

    if len(numbers) == 0:
        return None, calculation_variant, "ZERO_ATOMS"

    atomic_numbers = []

    for z in numbers:

        try:

            z_int = int(z)

            if z_int <= 0:
                return (
                    None,
                    calculation_variant,
                    f"INVALID_ATOMIC_NUMBER:{z}"
                )

            if z_int >= len(ELEMENTS):
                return (
                    None,
                    calculation_variant,
                    f"ATOMIC_NUMBER_OUT_OF_RANGE:{z}"
                )

            if atomic_number_to_symbol(z_int) is None:
                return (
                    None,
                    calculation_variant,
                    f"UNKNOWN_ELEMENT:{z}"
                )

            atomic_numbers.append(z_int)

        except Exception:

            return (
                None,
                calculation_variant,
                f"INVALID_ATOMIC_NUMBER:{z}"
            )

    # --------------------------------------------------------------------------
    # VALIDATE POSITIONS
    # --------------------------------------------------------------------------

    if len(numbers) != len(positions):

        return (
            None,
            calculation_variant,
            (
                "ATOM_POSITION_LENGTH_MISMATCH:"
                f"{len(numbers)}_vs_{len(positions)}"
            )
        )

    cartesian_coords = []

    for coord in positions:

        if not isinstance(coord, list):

            return (
                None,
                calculation_variant,
                "POSITION_NOT_LIST"
            )

        if len(coord) != 3:

            return (
                None,
                calculation_variant,
                "POSITION_NOT_3D"
            )

        try:

            cartesian_coords.append(
                [
                    float(coord[0]),
                    float(coord[1]),
                    float(coord[2])
                ]
            )

        except Exception:

            return (
                None,
                calculation_variant,
                "NON_NUMERIC_POSITION"
            )

    # --------------------------------------------------------------------------
    # VALIDATE LATTICE
    # --------------------------------------------------------------------------

    if len(cell) != 3:

        return (
            None,
            calculation_variant,
            "CELL_NOT_3_VECTORS"
        )

    lattice_mat = []

    for vector in cell:

        if not isinstance(vector, list):

            return (
                None,
                calculation_variant,
                "CELL_VECTOR_NOT_LIST"
            )

        if len(vector) != 3:

            return (
                None,
                calculation_variant,
                "CELL_VECTOR_NOT_3D"
            )

        try:

            lattice_mat.append(
                [
                    float(vector[0]),
                    float(vector[1]),
                    float(vector[2])
                ]
            )

        except Exception:

            return (
                None,
                calculation_variant,
                "NON_NUMERIC_CELL"
            )

    # --------------------------------------------------------------------------
    # VALIDATE PBC
    # --------------------------------------------------------------------------

    if len(pbc) != 3:

        return (
            None,
            calculation_variant,
            "PBC_NOT_LENGTH_3"
        )

    normalized_pbc = [
        bool(pbc[0]),
        bool(pbc[1]),
        bool(pbc[2])
    ]

    # --------------------------------------------------------------------------
    # ELEMENT SYMBOLS
    # --------------------------------------------------------------------------

    elements = [
        atomic_number_to_symbol(z)
        for z in atomic_numbers
    ]

    if any(element is None for element in elements):

        return (
            None,
            calculation_variant,
            "ELEMENT_CONVERSION_FAILED"
        )

    # --------------------------------------------------------------------------
    # NORMALIZED STRUCTURE
    # --------------------------------------------------------------------------

    normalized_structure = {

        "calculation_variant": calculation_variant,

        "atomic_numbers": atomic_numbers,

        "elements": elements,

        "cartesian_coords": cartesian_coords,

        "lattice_mat": lattice_mat,

        "pbc": normalized_pbc,

        # Optional raw calculation information
        "energy": structure.get("energy"),

        "magmom": structure.get("magmom"),

        "magmoms": structure.get("magmoms"),

        "forces": structure.get("forces"),

        "stress": structure.get("stress")
    }

    return (
        normalized_structure,
        calculation_variant,
        None
    )


# ==============================================================================
# RECURSIVE KEY SEARCH
# ==============================================================================

def recursive_find_key(data, candidate_keys):
    """
    Search recursively through dictionaries/lists for the first
    occurrence of one of candidate_keys.
    """

    if isinstance(data, dict):

        for key in candidate_keys:

            if key in data:

                value = data[key]

                if value is not None:
                    return value

        for value in data.values():

            found = recursive_find_key(
                value,
                candidate_keys
            )

            if found is not None:
                return found

    elif isinstance(data, list):

        for item in data:

            found = recursive_find_key(
                item,
                candidate_keys
            )

            if found is not None:
                return found

    return None


# ==============================================================================
# BAND GAP EXTRACTION
# ==============================================================================

def extract_bandgap(data):
    """
    Attempt to extract a bandgap from a C2DB JSON document.
    """

    if data is None:
        return ""

    candidate_keys = [

        "gap",
        "bandgap",
        "band_gap",

        "gap_hse",
        "hse_gap",

        "gap_dir",
        "gap_direct",

        "gap_ind",
        "gap_indirect"
    ]

    value = recursive_find_key(
        data,
        candidate_keys
    )

    return safe_float(value)


# ==============================================================================
# GENERIC PROPERTY EXTRACTION
# ==============================================================================

def extract_first_value(data, candidate_keys):
    """
    Extract first matching value recursively.
    """

    if data is None:
        return ""

    value = recursive_find_key(
        data,
        candidate_keys
    )

    if isinstance(value, (dict, list)):
        return to_json_string(value)

    if value is None:
        return ""

    return value


# ==============================================================================
# SOURCE ID / FORMULA PARSING
# ==============================================================================

def parse_source_metadata(structure_path):
    """
    Example path:

    materials/ABC2D6/1InNaAs2S6/1/structure.json

    We construct a unique source ID from the relative path.
    """

    relative = structure_path.relative_to(
        MATERIALS_ROOT
    )

    parts = relative.parts

    # Remove structure.json
    parts = parts[:-1]

    source_id = "/".join(parts)

    # Usually the penultimate parent hierarchy looks like:
    #
    # stoichiometry / formula_variant / calculation_variant
    #
    # Example:
    # ABC2D6 / 1InNaAs2S6 / 1
    #

    formula_candidate = ""

    if len(parts) >= 2:

        formula_candidate = parts[-2]

        # Remove leading variant integer if present.
        formula_candidate = re.sub(
            r"^\d+",
            "",
            formula_candidate
        )

    calculation_variant = ""

    if len(parts) >= 1:

        calculation_variant = str(parts[-1])

    return (
        source_id,
        formula_candidate,
        calculation_variant
    )


# ==============================================================================
# DIMENSIONALITY CLASSIFICATION
# ==============================================================================

def classify_pbc(pbc):
    """
    Classify periodic dimensionality.
    """

    if not isinstance(pbc, list):

        return "unknown"

    if len(pbc) != 3:

        return "unknown"

    periodic_dimensions = sum(
        1 for value in pbc
        if bool(value)
    )

    if periodic_dimensions == 3:
        return "3D"

    if periodic_dimensions == 2:
        return "2D"

    if periodic_dimensions == 1:
        return "1D"

    if periodic_dimensions == 0:
        return "0D"

    return "unknown"


# ==============================================================================
# MAIN BUILDER
# ==============================================================================

def main():

    print("=" * 80)
    print("BUILDING RAW C2DB DATASET")
    print("=" * 80)

    print(f"C2DB directory : {C2DB_DIR}")
    print(f"Materials root : {MATERIALS_ROOT}")
    print(f"Output CSV     : {OUTPUT_CSV}")
    print()

    if not MATERIALS_ROOT.exists():

        print("ERROR:")
        print(
            f"Materials directory not found: "
            f"{MATERIALS_ROOT}"
        )

        return

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------------------------
    # FIND STRUCTURES
    # --------------------------------------------------------------------------

    print("Scanning for structure.json files...")

    structure_files = sorted(
        MATERIALS_ROOT.rglob(
            "structure.json"
        )
    )

    total_files = len(
        structure_files
    )

    print(
        f"Structural record directories found: "
        f"{total_files}"
    )

    if total_files == 0:

        print("ERROR: No structure.json files found.")

        return

    print()
    print("=" * 80)
    print("PROCESSING RECORDS")
    print("=" * 80)

    rows = []

    # --------------------------------------------------------------------------
    # COUNTERS
    # --------------------------------------------------------------------------

    json_errors = 0

    structure_available = 0
    structurally_valid = 0

    data_available = 0
    hse_available = 0
    emass_available = 0

    formula_available = 0

    pbc_counter = Counter()
    dimensionality_counter = Counter()

    variant_counter = Counter()

    source_ids = []

    # --------------------------------------------------------------------------
    # PROCESS EACH STRUCTURE
    # --------------------------------------------------------------------------

    for index, structure_path in enumerate(
        structure_files,
        start=1
    ):

        record_dir = structure_path.parent

        data_path = (
            record_dir / "data.json"
        )

        hse_path = (
            record_dir / "hse.json"
        )

        emass_path = (
            record_dir / "emass.json"
        )

        # ----------------------------------------------------------------------
        # SOURCE METADATA
        # ----------------------------------------------------------------------

        (
            source_id,
            path_formula,
            path_variant
        ) = parse_source_metadata(
            structure_path
        )

        source_ids.append(
            source_id
        )

        # ----------------------------------------------------------------------
        # STRUCTURE
        # ----------------------------------------------------------------------

        (
            normalized_structure,
            structure_variant,
            structure_error
        ) = parse_c2db_structure(
            structure_path
        )

        structure_present = (
            normalized_structure is not None
        )

        if structure_present:

            structure_available += 1

            structurally_valid += 1

            pbc = normalized_structure[
                "pbc"
            ]

            pbc_key = str(
                tuple(pbc)
            )

            pbc_counter[
                pbc_key
            ] += 1

            dimension = classify_pbc(
                pbc
            )

            dimensionality_counter[
                dimension
            ] += 1

            structure_json = to_json_string(
                normalized_structure
            )

            atomic_numbers_json = to_json_string(
                normalized_structure[
                    "atomic_numbers"
                ]
            )

            elements_json = to_json_string(
                normalized_structure[
                    "elements"
                ]
            )

            positions_json = to_json_string(
                normalized_structure[
                    "cartesian_coords"
                ]
            )

            lattice_json = to_json_string(
                normalized_structure[
                    "lattice_mat"
                ]
            )

            pbc_json = to_json_string(
                normalized_structure[
                    "pbc"
                ]
            )

            number_of_atoms = len(
                normalized_structure[
                    "atomic_numbers"
                ]
            )

        else:

            if (
                structure_error
                and structure_error.startswith(
                    "JSON_LOAD_ERROR"
                )
            ):

                json_errors += 1

            structure_json = ""

            atomic_numbers_json = ""
            elements_json = ""
            positions_json = ""
            lattice_json = ""
            pbc_json = ""

            number_of_atoms = ""

            dimension = ""

        # ----------------------------------------------------------------------
        # CALCULATION VARIANT
        # ----------------------------------------------------------------------

        calculation_variant = (
            structure_variant
            if structure_variant
            else path_variant
        )

        if calculation_variant:

            variant_counter[
                calculation_variant
            ] += 1

        # ----------------------------------------------------------------------
        # FORMULA
        # ----------------------------------------------------------------------

        formula = path_formula

        if not formula and normalized_structure:

            formula = formula_from_atomic_numbers(
                normalized_structure[
                    "atomic_numbers"
                ]
            )

        if formula:

            formula_available += 1

        # ----------------------------------------------------------------------
        # DATA.JSON
        # ----------------------------------------------------------------------

        data_exists = (
            data_path.exists()
        )

        data_json = None

        data_error = ""

        if data_exists:

            data_available += 1

            data_json, data_error = load_json(
                data_path
            )

            if data_error is not None:

                json_errors += 1

        # ----------------------------------------------------------------------
        # HSE.JSON
        # ----------------------------------------------------------------------

        hse_exists = (
            hse_path.exists()
        )

        hse_json = None

        hse_error = ""

        if hse_exists:

            hse_available += 1

            hse_json, hse_error = load_json(
                hse_path
            )

            if hse_error is not None:

                json_errors += 1

        # ----------------------------------------------------------------------
        # EMASS.JSON
        # ----------------------------------------------------------------------

        emass_exists = (
            emass_path.exists()
        )

        emass_json = None

        emass_error = ""

        if emass_exists:

            emass_available += 1

            emass_json, emass_error = load_json(
                emass_path
            )

            if emass_error is not None:

                json_errors += 1

        # ----------------------------------------------------------------------
        # LABEL EXTRACTION
        # ----------------------------------------------------------------------

        data_bandgap = extract_bandgap(
            data_json
        )

        hse_bandgap = extract_bandgap(
            hse_json
        )

        # ----------------------------------------------------------------------
        # ROW
        # ----------------------------------------------------------------------

        row = {

            "source": "C2DB",

            "source_id": source_id,

            "formula": formula,

            "calculation_variant": calculation_variant,

            "number_of_atoms": number_of_atoms,

            "dimension": dimension,

            "structure": structure_json,

            "atomic_numbers": atomic_numbers_json,

            "elements": elements_json,

            "cartesian_coords": positions_json,

            "lattice_mat": lattice_json,

            "pbc": pbc_json,

            "structurally_valid": (
                1 if structure_present
                else 0
            ),

            "structure_error": (
                structure_error
                if structure_error
                else ""
            ),

            "data_json_available": (
                1 if data_exists
                else 0
            ),

            "hse_json_available": (
                1 if hse_exists
                else 0
            ),

            "emass_json_available": (
                1 if emass_exists
                else 0
            ),

            "data_bandgap": data_bandgap,

            "hse_bandgap": hse_bandgap,

            "data_json": to_json_string(
                data_json
            ),

            "hse_json": to_json_string(
                hse_json
            ),

            "emass_json": to_json_string(
                emass_json
            )
        }

        rows.append(
            row
        )

        # ----------------------------------------------------------------------
        # PROGRESS
        # ----------------------------------------------------------------------

        if (
            index == 1
            or index % 1000 == 0
            or index == total_files
        ):

            print(
                f"Processed {index}/{total_files} | "
                f"Structures valid: {structurally_valid} | "
                f"Data: {data_available} | "
                f"HSE: {hse_available}"
            )

    # ==========================================================================
    # WRITE CSV
    # ==========================================================================

    if len(rows) == 0:

        print()
        print("ERROR: No rows generated.")

        return

    fieldnames = list(
        rows[0].keys()
    )

    print()
    print("Writing RAW C2DB CSV...")

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    # ==========================================================================
    # DUPLICATE ANALYSIS
    # ==========================================================================

    source_id_counts = Counter(
        source_ids
    )

    duplicate_source_ids = sum(
        count - 1
        for count in source_id_counts.values()
        if count > 1
    )

    unique_formulas = len(
        {
            row["formula"]
            for row in rows
            if row["formula"]
        }
    )

    hse_bandgap_records = sum(
        1
        for row in rows
        if row["hse_bandgap"] != ""
    )

    data_bandgap_records = sum(
        1
        for row in rows
        if row["data_bandgap"] != ""
    )

    paired_bandgap_records = sum(
        1
        for row in rows
        if (
            row["data_bandgap"] != ""
            and row["hse_bandgap"] != ""
        )
    )

    # ==========================================================================
    # AUDIT CSV
    # ==========================================================================

    audit_rows = [

        (
            "Total structural records",
            total_files
        ),

        (
            "Unique source IDs",
            len(set(source_ids))
        ),

        (
            "Unique formulas",
            unique_formulas
        ),

        (
            "Structures available",
            structure_available
        ),

        (
            "Structurally valid",
            structurally_valid
        ),

        (
            "data.json available",
            data_available
        ),

        (
            "hse.json available",
            hse_available
        ),

        (
            "emass.json available",
            emass_available
        ),

        (
            "Formula available",
            formula_available
        ),

        (
            "HSE bandgap extracted",
            hse_bandgap_records
        ),

        (
            "Low-fidelity bandgap extracted",
            data_bandgap_records
        ),

        (
            "Low+HSE paired bandgaps",
            paired_bandgap_records
        ),

        (
            "Duplicate source IDs",
            duplicate_source_ids
        ),

        (
            "Records with JSON errors",
            json_errors
        )
    ]

    with open(
        AUDIT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(
            f
        )

        writer.writerow(
            [
                "metric",
                "value"
            ]
        )

        for metric, value in audit_rows:

            writer.writerow(
                [
                    metric,
                    value
                ]
            )

        writer.writerow(
            []
        )

        writer.writerow(
            [
                "calculation_variant",
                "count"
            ]
        )

        for variant, count in sorted(
            variant_counter.items(),
            key=lambda item: (
                int(item[0])
                if item[0].isdigit()
                else 999999,
                item[0]
            )
        ):

            writer.writerow(
                [
                    variant,
                    count
                ]
            )

        writer.writerow(
            []
        )

        writer.writerow(
            [
                "pbc_pattern",
                "count"
            ]
        )

        for pattern, count in sorted(
            pbc_counter.items()
        ):

            writer.writerow(
                [
                    pattern,
                    count
                ]
            )

        writer.writerow(
            []
        )

        writer.writerow(
            [
                "dimension",
                "count"
            ]
        )

        for dimension, count in sorted(
            dimensionality_counter.items()
        ):

            writer.writerow(
                [
                    dimension,
                    count
                ]
            )

    # ==========================================================================
    # FINAL REPORT
    # ==========================================================================

    print()
    print("=" * 80)
    print("RAW C2DB CSV CREATED")
    print("=" * 80)

    print(f"Output: {OUTPUT_CSV}")
    print()

    print(
        f"Total structural records : {total_files}"
    )

    print(
        f"Unique source IDs        : "
        f"{len(set(source_ids))}"
    )

    print(
        f"Unique formulas          : "
        f"{unique_formulas}"
    )

    print(
        f"Structures available     : "
        f"{structure_available}/{total_files}"
    )

    print(
        f"Structurally valid       : "
        f"{structurally_valid}/{total_files}"
    )

    print(
        f"data.json available      : "
        f"{data_available}/{total_files}"
    )

    print(
        f"hse.json available       : "
        f"{hse_available}/{total_files}"
    )

    print(
        f"emass.json available     : "
        f"{emass_available}/{total_files}"
    )

    print(
        f"Formula available        : "
        f"{formula_available}/{total_files}"
    )

    print(
        f"HSE bandgap extracted    : "
        f"{hse_bandgap_records}"
    )

    print(
        f"Low bandgap extracted    : "
        f"{data_bandgap_records}"
    )

    print(
        f"Low + HSE paired labels  : "
        f"{paired_bandgap_records}"
    )

    print(
        f"Duplicate source IDs     : "
        f"{duplicate_source_ids}"
    )

    print(
        f"Records with JSON errors : "
        f"{json_errors}"
    )

    print()
    print("=" * 80)
    print("CALCULATION VARIANTS")
    print("=" * 80)

    for variant, count in sorted(
        variant_counter.items(),
        key=lambda item: (
            int(item[0])
            if item[0].isdigit()
            else 999999,
            item[0]
        )
    ):

        print(
            f"{variant} : {count}"
        )

    print()
    print("=" * 80)
    print("DIMENSIONALITY")
    print("=" * 80)

    for dimension, count in sorted(
        dimensionality_counter.items()
    ):

        print(
            f"{dimension} : {count}"
        )

    print()
    print("=" * 80)
    print("AUDIT")
    print("=" * 80)

    print(
        f"Audit saved: {AUDIT_CSV}"
    )

    print()
    print("Done.")


# ==============================================================================
# ENTRY POINT
# ==============================================================================

if __name__ == "__main__":

    main()
