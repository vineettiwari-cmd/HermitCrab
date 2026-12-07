import os
import json
import csv
from pathlib import Path
from collections import Counter

BASE_DIR = Path.home() / "material_discovery_raw_structures"
C2DB_DIR = BASE_DIR / "C2DB"
MATERIALS_DIR = C2DB_DIR / "materials"

OUTPUT_DIR = BASE_DIR / "C2DB_raw"
OUTPUT_CSV = OUTPUT_DIR / "RAW_C2DB.csv"
AUDIT_CSV = OUTPUT_DIR / "RAW_C2DB_AUDIT.csv"

JSON_ENCODING = "utf-8"


def load_json(path):
    try:
        with open(path, "r", encoding=JSON_ENCODING) as f:
            return json.load(f), None
    except Exception as e:
        return None, str(e)


def json_compact(obj):
    if obj is None:
        return ""
    return json.dumps(
        obj,
        separators=(",", ":"),
        ensure_ascii=False
    )


def safe_value(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json_compact(value)
    return value


def get_nested(data, keys):
    current = data

    for key in keys:
        if not isinstance(current, dict):
            return None

        if key not in current:
            return None

        current = current[key]

    return current


def first_existing(data, candidates):
    if not isinstance(data, dict):
        return None

    for candidate in candidates:
        if isinstance(candidate, str):
            if candidate in data:
                value = data[candidate]
                if value is not None:
                    return value

        elif isinstance(candidate, (list, tuple)):
            value = get_nested(data, candidate)

            if value is not None:
                return value

    return None


def find_numeric_value(data, candidates):
    value = first_existing(data, candidates)

    if value is None:
        return None

    if isinstance(value, bool):
        return None

    try:
        return float(value)
    except Exception:
        return None


def find_string_value(data, candidates):
    value = first_existing(data, candidates)

    if value is None:
        return None

    if isinstance(value, (dict, list)):
        return json_compact(value)

    return str(value)


def extract_formula_from_path(record_dir):
    parts = record_dir.parts

    try:
        materials_index = parts.index("materials")
    except ValueError:
        return None

    if len(parts) > materials_index + 2:
        material_name = parts[materials_index + 2]

        return material_name

    return None


def build_source_id(record_dir):
    relative = record_dir.relative_to(MATERIALS_DIR)

    return str(relative)


def extract_material_directory(record_dir):
    relative = record_dir.relative_to(MATERIALS_DIR)
    parts = relative.parts

    if len(parts) >= 2:
        return "/".join(parts[:2])

    return str(relative)


def extract_variant(record_dir):
    relative = record_dir.relative_to(MATERIALS_DIR)
    parts = relative.parts

    if len(parts) >= 3:
        return parts[2]

    return ""


def structure_is_valid(structure):
    if not isinstance(structure, dict):
        return False

    required_groups = [
        ["cell", "lattice", "lattice_vectors"],
        ["positions", "scaled_positions", "sites"],
        ["numbers", "symbols", "species", "elements"]
    ]

    for group in required_groups:
        found = False

        for key in group:
            if key in structure:
                value = structure[key]

                if value is not None:
                    found = True
                    break

        if not found:
            return False

    return True


def extract_structure_metadata(structure):
    result = {
        "n_atoms": None,
        "elements": None,
        "structure_keys": None
    }

    if not isinstance(structure, dict):
        return result

    result["structure_keys"] = "|".join(
        sorted(structure.keys())
    )

    for key in ["numbers", "symbols", "species", "elements"]:
        if key in structure:
            value = structure[key]

            if isinstance(value, list):
                result["n_atoms"] = len(value)

                if key in ["symbols", "species", "elements"]:
                    try:
                        unique_elements = sorted(
                            set(
                                str(x)
                                for x in value
                            )
                        )

                        result["elements"] = "|".join(
                            unique_elements
                        )

                    except Exception:
                        pass

                break

    return result


def extract_data_metadata(data):
    return {
        "formula_from_data": find_string_value(
            data,
            [
                "formula",
                "chemical_formula",
                "formula_pretty",
                "reduced_formula",
                ["results", "formula"]
            ]
        ),

        "uid": find_string_value(
            data,
            [
                "uid",
                "id",
                "material_id",
                "identifier"
            ]
        ),

        "band_gap_data": find_numeric_value(
            data,
            [
                "band_gap",
                "bandgap",
                "gap",
                "gap_indirect",
                "gap_direct",
                ["results", "band_gap"],
                ["results", "bandgap"]
            ]
        ),

        "energy_above_hull": find_numeric_value(
            data,
            [
                "energy_above_hull",
                "ehull",
                "e_above_hull"
            ]
        ),

        "formation_energy": find_numeric_value(
            data,
            [
                "formation_energy",
                "formation_energy_per_atom",
                "eform"
            ]
        )
    }


def extract_hse_metadata(hse):
    return {
        "band_gap_hse": find_numeric_value(
            hse,
            [
                "band_gap",
                "bandgap",
                "gap",
                "gap_indirect",
                "gap_direct",
                "hse_gap",
                ["results", "band_gap"],
                ["results", "bandgap"],
                ["results", "gap"]
            ]
        )
    }


def get_record_directories():
    record_dirs = []

    for structure_path in MATERIALS_DIR.rglob("structure.json"):
        record_dirs.append(
            structure_path.parent
        )

    return sorted(record_dirs)


def main():

    print("=" * 80)
    print("BUILDING RAW C2DB DATASET")
    print("=" * 80)

    print("C2DB directory : {}".format(C2DB_DIR))
    print("Materials root : {}".format(MATERIALS_DIR))
    print("Output CSV     : {}".format(OUTPUT_CSV))
    print()

    if not C2DB_DIR.exists():
        raise RuntimeError(
            "C2DB directory does not exist: {}".format(
                C2DB_DIR
            )
        )

    if not MATERIALS_DIR.exists():
        raise RuntimeError(
            "materials directory does not exist: {}".format(
                MATERIALS_DIR
            )
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Scanning for structure.json files...")
    record_dirs = get_record_directories()

    total_candidates = len(record_dirs)

    print(
        "Structural record directories found: {}".format(
            total_candidates
        )
    )

    if total_candidates == 0:
        raise RuntimeError(
            "No structure.json files were found."
        )

    fieldnames = [
        "source",
        "source_id",
        "material_directory",
        "composition_group",
        "material_name",
        "calculation_variant",
        "relative_path",
        "formula",
        "formula_from_data",
        "uid",
        "band_gap_data",
        "band_gap_hse",
        "energy_above_hull",
        "formation_energy",
        "structure_available",
        "structure_valid",
        "n_atoms",
        "elements",
        "structure_keys",
        "has_data_json",
        "has_hse_json",
        "has_emass_json",
        "data_json",
        "structure_json",
        "hse_json"
    ]

    audit_rows = []

    total_records = 0
    structure_available = 0
    structure_valid_count = 0
    data_available = 0
    hse_available = 0
    emass_available = 0
    formula_available = 0

    parse_errors = 0
    duplicate_source_ids = 0

    source_ids_seen = set()

    formula_counter = Counter()
    variant_counter = Counter()
    composition_group_counter = Counter()

    print()
    print("=" * 80)
    print("PROCESSING RECORDS")
    print("=" * 80)

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for index, record_dir in enumerate(
            record_dirs,
            start=1
        ):

            structure_path = (
                record_dir / "structure.json"
            )

            data_path = (
                record_dir / "data.json"
            )

            hse_path = (
                record_dir / "hse.json"
            )

            emass_path = (
                record_dir / "emass.json"
            )

            relative_path = record_dir.relative_to(
                MATERIALS_DIR
            )

            relative_parts = relative_path.parts

            composition_group = (
                relative_parts[0]
                if len(relative_parts) >= 1
                else ""
            )

            material_name = (
                relative_parts[1]
                if len(relative_parts) >= 2
                else ""
            )

            calculation_variant = (
                relative_parts[2]
                if len(relative_parts) >= 3
                else ""
            )

            source_id = build_source_id(
                record_dir
            )

            if source_id in source_ids_seen:
                duplicate_source_ids += 1

            source_ids_seen.add(
                source_id
            )

            structure, structure_error = load_json(
                structure_path
            )

            data = None
            data_error = None

            hse = None
            hse_error = None

            if data_path.exists():

                data_available += 1

                data, data_error = load_json(
                    data_path
                )

            if hse_path.exists():

                hse_available += 1

                hse, hse_error = load_json(
                    hse_path
                )

            if emass_path.exists():
                emass_available += 1

            has_structure = (
                structure is not None
            )

            if has_structure:
                structure_available += 1

            is_valid_structure = (
                structure_is_valid(structure)
            )

            if is_valid_structure:
                structure_valid_count += 1

            structure_metadata = (
                extract_structure_metadata(
                    structure
                )
            )

            data_metadata = (
                extract_data_metadata(
                    data
                )
            )

            hse_metadata = (
                extract_hse_metadata(
                    hse
                )
            )

            formula = (
                data_metadata[
                    "formula_from_data"
                ]
            )

            if not formula:
                formula = extract_formula_from_path(
                    record_dir
                )

            if formula:
                formula_available += 1
                formula_counter[formula] += 1

            composition_group_counter[
                composition_group
            ] += 1

            variant_counter[
                calculation_variant
            ] += 1

            row = {
                "source": "C2DB",
                "source_id": source_id,
                "material_directory":
                    extract_material_directory(
                        record_dir
                    ),
                "composition_group":
                    composition_group,
                "material_name":
                    material_name,
                "calculation_variant":
                    calculation_variant,
                "relative_path":
                    str(relative_path),
                "formula":
                    formula or "",
                "formula_from_data":
                    data_metadata[
                        "formula_from_data"
                    ] or "",
                "uid":
                    data_metadata[
                        "uid"
                    ] or "",
                "band_gap_data":
                    data_metadata[
                        "band_gap_data"
                    ],
                "band_gap_hse":
                    hse_metadata[
                        "band_gap_hse"
                    ],
                "energy_above_hull":
                    data_metadata[
                        "energy_above_hull"
                    ],
                "formation_energy":
                    data_metadata[
                        "formation_energy"
                    ],
                "structure_available":
                    has_structure,
                "structure_valid":
                    is_valid_structure,
                "n_atoms":
                    structure_metadata[
                        "n_atoms"
                    ],
                "elements":
                    structure_metadata[
                        "elements"
                    ] or "",
                "structure_keys":
                    structure_metadata[
                        "structure_keys"
                    ] or "",
                "has_data_json":
                    data_path.exists(),
                "has_hse_json":
                    hse_path.exists(),
                "has_emass_json":
                    emass_path.exists(),
                "data_json":
                    json_compact(data),
                "structure_json":
                    json_compact(structure),
                "hse_json":
                    json_compact(hse)
            }

            writer.writerow(
                {
                    key: safe_value(
                        value
                    )
                    for key, value
                    in row.items()
                }
            )

            total_records += 1

            errors = []

            if structure_error:
                errors.append(
                    "structure.json: {}".format(
                        structure_error
                    )
                )

            if data_error:
                errors.append(
                    "data.json: {}".format(
                        data_error
                    )
                )

            if hse_error:
                errors.append(
                    "hse.json: {}".format(
                        hse_error
                    )
                )

            if errors:
                parse_errors += 1

            audit_rows.append(
                {
                    "source_id":
                        source_id,
                    "relative_path":
                        str(relative_path),
                    "has_structure":
                        has_structure,
                    "structure_valid":
                        is_valid_structure,
                    "has_data_json":
                        data_path.exists(),
                    "has_hse_json":
                        hse_path.exists(),
                    "has_emass_json":
                        emass_path.exists(),
                    "errors":
                        " | ".join(errors)
                }
            )

            if (
                index == 1
                or index % 1000 == 0
                or index == total_candidates
            ):

                print(
                    "Processed {}/{} | Structures: {} | "
                    "Data: {} | HSE: {}".format(
                        index,
                        total_candidates,
                        structure_available,
                        data_available,
                        hse_available
                    )
                )

    audit_fieldnames = [
        "source_id",
        "relative_path",
        "has_structure",
        "structure_valid",
        "has_data_json",
        "has_hse_json",
        "has_emass_json",
        "errors"
    ]

    with open(
        AUDIT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as audit_file:

        audit_writer = csv.DictWriter(
            audit_file,
            fieldnames=audit_fieldnames
        )

        audit_writer.writeheader()

        for row in audit_rows:
            audit_writer.writerow(
                row
            )

    unique_source_ids = len(
        source_ids_seen
    )

    unique_formulas = len(
        formula_counter
    )

    print()
    print("=" * 80)
    print("RAW C2DB CSV CREATED")
    print("=" * 80)

    print("Output: {}".format(
        OUTPUT_CSV
    ))

    print()
    print(
        "Total structural records : {}".format(
            total_records
        )
    )

    print(
        "Unique source IDs        : {}".format(
            unique_source_ids
        )
    )

    print(
        "Unique formulas          : {}".format(
            unique_formulas
        )
    )

    print(
        "Structures available     : {}/{}".format(
            structure_available,
            total_records
        )
    )

    print(
        "Structurally valid       : {}/{}".format(
            structure_valid_count,
            total_records
        )
    )

    print(
        "data.json available      : {}/{}".format(
            data_available,
            total_records
        )
    )

    print(
        "hse.json available       : {}/{}".format(
            hse_available,
            total_records
        )
    )

    print(
        "emass.json available     : {}/{}".format(
            emass_available,
            total_records
        )
    )

    print(
        "Formula available        : {}/{}".format(
            formula_available,
            total_records
        )
    )

    print(
        "Duplicate source IDs     : {}".format(
            duplicate_source_ids
        )
    )

    print(
        "Records with JSON errors : {}".format(
            parse_errors
        )
    )

    print()
    print("=" * 80)
    print("CALCULATION VARIANTS")
    print("=" * 80)

    for variant, count in sorted(
        variant_counter.items()
    ):
        print(
            "{} : {}".format(
                variant,
                count
            )
        )

    print()
    print("=" * 80)
    print("AUDIT")
    print("=" * 80)

    print(
        "Audit saved: {}".format(
            AUDIT_CSV
        )
    )

    print()
    print("Done.")


if __name__ == "__main__":
    main()
