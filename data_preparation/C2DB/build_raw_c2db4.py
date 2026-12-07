import json
import math
import csv
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

C2DB_DIR = Path.home() / "material_discovery_raw_structures" / "C2DB"
MATERIALS_ROOT = C2DB_DIR / "materials"
OUTPUT_DIR = Path.home() / "material_discovery_raw_structures" / "C2DB_raw"
OUTPUT_CSV = OUTPUT_DIR / "RAW_C2DB.csv"
AUDIT_CSV = OUTPUT_DIR / "RAW_C2DB_AUDIT.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def finite_number(value):
    try:
        value = float(value)
        return math.isfinite(value)
    except Exception:
        return False

def clean_value(value):
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

def extract_structure(structure_data):
    if not isinstance(structure_data, dict):
        return None

    if "numbers" in structure_data:
        candidate = structure_data
    else:
        candidate = None
        for value in structure_data.values():
            if isinstance(value, dict) and "numbers" in value and "positions" in value:
                candidate = value
                break

    if candidate is None:
        return None

    numbers = candidate.get("numbers")
    positions = candidate.get("positions")
    cell = candidate.get("cell")
    pbc = candidate.get("pbc")

    if not isinstance(numbers, list) or len(numbers) == 0:
        return None

    if not isinstance(positions, list) or len(positions) != len(numbers):
        return None

    if not isinstance(cell, list) or len(cell) != 3:
        return None

    if not isinstance(pbc, list) or len(pbc) != 3:
        return None

    return candidate

def get_nested_value(data, paths):
    for path in paths:
        current = data
        valid = True

        for key in path:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                valid = False
                break

        if valid and current is not None:
            return current

    return None

def extract_formula_from_path(record_dir):
    parts = record_dir.parts

    if len(parts) >= 2:
        material_name = parts[-2]

        if material_name.startswith("1") or material_name.startswith("2") or material_name.startswith("3"):
            i = 0
            while i < len(material_name) and material_name[i].isdigit():
                i += 1
            if i < len(material_name):
                return material_name[i:]

        return material_name

    return None

def extract_formula(data_json, fallback_formula):
    if not isinstance(data_json, dict):
        return fallback_formula

    formula = get_nested_value(
        data_json,
        [
            ("formula",),
            ("chemical_formula",),
            ("formula_reduced",),
            ("formula_reduced_abc",),
            ("atoms", "formula"),
            ("structure", "formula"),
        ],
    )

    if isinstance(formula, str) and formula.strip():
        return formula.strip()

    return fallback_formula

def extract_low_bandgap(data_json):
    if not isinstance(data_json, dict):
        return None

    candidate_paths = [
        ("gap",),
        ("bandgap",),
        ("band_gap",),
        ("gap_nosoc",),
        ("gap_pbe",),
        ("gap_gga",),
        ("band_gap_pbe",),
        ("band_gap_nosoc",),
        ("results", "gap"),
        ("results", "bandgap"),
        ("results", "band_gap"),
        ("electronic", "gap"),
        ("electronic", "bandgap"),
        ("electronic", "band_gap"),
        ("bands", "gap"),
        ("bands", "bandgap"),
    ]

    for path in candidate_paths:
        value = get_nested_value(data_json, [path])

        if finite_number(value):
            value = float(value)
            if value >= 0:
                return value

    return None

def extract_data_property(data_json, names):
    if not isinstance(data_json, dict):
        return None

    paths = []

    for name in names:
        paths.extend(
            [
                (name,),
                ("results", name),
                ("electronic", name),
                ("properties", name),
            ]
        )

    value = get_nested_value(data_json, paths)

    if finite_number(value):
        return float(value)

    return None

def extract_hse_gap(hse_data):
    if not isinstance(hse_data, dict):
        return None, None, None, None

    efermi = hse_data.get("efermi")
    eig = hse_data.get("eig_soc_mk")

    if not finite_number(efermi):
        return None, None, None, None

    if not isinstance(eig, list) or len(eig) == 0:
        return None, None, None, None

    try:
        eig_array = np.asarray(eig, dtype=float)
    except Exception:
        return None, None, None, None

    if eig_array.ndim != 2 or eig_array.size == 0:
        return None, None, None, None

    if not np.all(np.isfinite(eig_array)):
        eig_array = eig_array[np.isfinite(eig_array)]

    if eig_array.size == 0:
        return None, None, None, None

    efermi = float(efermi)

    occupied = eig_array[eig_array <= efermi]
    unoccupied = eig_array[eig_array > efermi]

    if occupied.size == 0 or unoccupied.size == 0:
        return None, None, None, None

    vbm = float(np.max(occupied))
    cbm = float(np.min(unoccupied))
    gap = float(cbm - vbm)

    if gap < 0:
        return None, None, None, None

    return gap, vbm, cbm, False

def serialize_list(value):
    if value is None:
        return None

    try:
        return json.dumps(value, separators=(",", ":"))
    except Exception:
        return None

print("=" * 80)
print("BUILDING FINAL RAW C2DB DATASET")
print("=" * 80)
print(f"C2DB directory : {C2DB_DIR}")
print(f"Materials root : {MATERIALS_ROOT}")
print(f"Output CSV     : {OUTPUT_CSV}")
print()

if not MATERIALS_ROOT.exists():
    raise FileNotFoundError(f"Materials directory not found: {MATERIALS_ROOT}")

structure_files = sorted(MATERIALS_ROOT.rglob("structure.json"))

print("Scanning for structure.json files...")
print(f"Structural record directories found: {len(structure_files)}")
print()

print("=" * 80)
print("PROCESSING RECORDS")
print("=" * 80)

records = []
audit_records = []

total_structures = 0
valid_structures = 0
data_available = 0
hse_available = 0
emass_available = 0
formula_available = 0
hse_gap_extracted = 0
low_gap_extracted = 0
paired_labels = 0
json_errors = 0

for index, structure_path in enumerate(structure_files, start=1):
    record_dir = structure_path.parent
    data_path = record_dir / "data.json"
    hse_path = record_dir / "hse.json"
    emass_path = record_dir / "emass.json"

    source_id = str(record_dir.relative_to(MATERIALS_ROOT))
    fallback_formula = extract_formula_from_path(record_dir)

    total_structures += 1

    structure_data = None
    data_json = None
    hse_json = None
    emass_json = None

    structure_valid = False
    has_data = False
    has_hse = False
    has_emass = False

    try:
        structure_data = load_json(structure_path)
        structure = extract_structure(structure_data)

        if structure is not None:
            structure_valid = True
            valid_structures += 1
        else:
            structure = None

    except Exception:
        json_errors += 1
        structure = None

    if data_path.exists():
        try:
            data_json = load_json(data_path)
            has_data = True
            data_available += 1
        except Exception:
            json_errors += 1

    if hse_path.exists():
        try:
            hse_json = load_json(hse_path)
            has_hse = True
            hse_available += 1
        except Exception:
            json_errors += 1

    if emass_path.exists():
        try:
            emass_json = load_json(emass_path)
            has_emass = True
            emass_available += 1
        except Exception:
            json_errors += 1

    formula = extract_formula(data_json, fallback_formula)

    if isinstance(formula, str) and formula.strip():
        formula_available += 1
    else:
        formula = None

    low_gap = extract_low_bandgap(data_json)

    if low_gap is not None:
        low_gap_extracted += 1

    hse_gap = None
    hse_vbm = None
    hse_cbm = None
    hse_metal = None

    if hse_json is not None:
        hse_gap, hse_vbm, hse_cbm, hse_metal = extract_hse_gap(hse_json)

    if hse_gap is not None:
        hse_gap_extracted += 1

    if low_gap is not None and hse_gap is not None:
        paired_labels += 1

    atomic_numbers = None
    positions = None
    cell = None
    pbc = None
    energy = None
    magmom = None
    magmoms = None
    forces = None
    stress = None
    n_atoms = None

    if structure is not None:
        atomic_numbers = structure.get("numbers")
        positions = structure.get("positions")
        cell = structure.get("cell")
        pbc = structure.get("pbc")
        energy = clean_value(structure.get("energy"))
        magmom = clean_value(structure.get("magmom"))
        magmoms = structure.get("magmoms")
        forces = structure.get("forces")
        stress = structure.get("stress")
        n_atoms = len(atomic_numbers) if isinstance(atomic_numbers, list) else None

    record = {
        "source_id": source_id,
        "formula": formula,
        "n_atoms": n_atoms,
        "atomic_numbers": serialize_list(atomic_numbers),
        "positions": serialize_list(positions),
        "cell": serialize_list(cell),
        "pbc": serialize_list(pbc),
        "energy": energy,
        "magmom": magmom,
        "magmoms": serialize_list(magmoms),
        "forces": serialize_list(forces),
        "stress": serialize_list(stress),
        "low_bandgap_eV": low_gap,
        "hse_bandgap_eV": hse_gap,
        "hse_vbm_eV": hse_vbm,
        "hse_cbm_eV": hse_cbm,
        "hse_is_metal": hse_metal,
        "has_structure": structure_valid,
        "has_data": has_data,
        "has_hse": has_hse,
        "has_emass": has_emass,
    }

    records.append(record)

    audit_records.append(
        {
            "source_id": source_id,
            "formula": formula,
            "structure_valid": structure_valid,
            "data_available": has_data,
            "hse_available": has_hse,
            "emass_available": has_emass,
            "low_bandgap_extracted": low_gap is not None,
            "hse_bandgap_extracted": hse_gap is not None,
            "low_bandgap_eV": low_gap,
            "hse_bandgap_eV": hse_gap,
        }
    )

    if index == 1 or index % 1000 == 0 or index == len(structure_files):
        print(
            f"Processed {index}/{len(structure_files)} | "
            f"Structures valid: {valid_structures} | "
            f"Data: {data_available} | "
            f"HSE: {hse_available} | "
            f"HSE gaps: {hse_gap_extracted}"
        )

print()
print("Writing final RAW C2DB CSV...")

df = pd.DataFrame(records)

column_order = [
    "source_id",
    "formula",
    "n_atoms",
    "atomic_numbers",
    "positions",
    "cell",
    "pbc",
    "energy",
    "magmom",
    "magmoms",
    "forces",
    "stress",
    "low_bandgap_eV",
    "hse_bandgap_eV",
    "hse_vbm_eV",
    "hse_cbm_eV",
    "hse_is_metal",
    "has_structure",
    "has_data",
    "has_hse",
    "has_emass",
]

df = df[column_order]

df.to_csv(
    OUTPUT_CSV,
    index=False,
    quoting=csv.QUOTE_MINIMAL,
)

audit_df = pd.DataFrame(audit_records)

audit_df.to_csv(
    AUDIT_CSV,
    index=False,
    quoting=csv.QUOTE_MINIMAL,
)

unique_source_ids = df["source_id"].nunique()
unique_formulas = df["formula"].nunique(dropna=True)
duplicate_source_ids = len(df) - unique_source_ids

print()
print("=" * 80)
print("FINAL RAW C2DB CSV CREATED")
print("=" * 80)
print(f"Output: {OUTPUT_CSV}")
print()
print(f"Total structural records : {total_structures}")
print(f"Unique source IDs        : {unique_source_ids}")
print(f"Unique formulas          : {unique_formulas}")
print(f"Structures available     : {total_structures}/{total_structures}")
print(f"Structurally valid       : {valid_structures}/{total_structures}")
print(f"data.json available      : {data_available}/{total_structures}")
print(f"hse.json available       : {hse_available}/{total_structures}")
print(f"emass.json available     : {emass_available}/{total_structures}")
print(f"Formula available        : {formula_available}/{total_structures}")
print(f"HSE bandgap extracted    : {hse_gap_extracted}")
print(f"Low bandgap extracted    : {low_gap_extracted}")
print(f"Low + HSE paired labels  : {paired_labels}")
print(f"Duplicate source IDs     : {duplicate_source_ids}")
print(f"Records with JSON errors : {json_errors}")
print()

print("=" * 80)
print("AUDIT")
print("=" * 80)
print(f"Audit saved: {AUDIT_CSV}")
print()
print("Done.")
