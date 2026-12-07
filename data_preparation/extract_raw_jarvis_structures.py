import os
import json
import gzip
import csv
import math

BASE = str(__import__('pathlib').Path(__file__).resolve().parents[0]) + "/"

DATASETS = {
    "JARVIS_3D": {
        "input": os.path.join(BASE, "JARVIS_3D", "RAW_JARVIS_3D_COMPLETE.json.gz"),
        "output": os.path.join(BASE, "JARVIS_3D", "RAW_JARVIS_3D_STRUCTURES.csv")
    },
    "JARVIS_2D": {
        "input": os.path.join(BASE, "JARVIS_2D", "RAW_JARVIS_2D_COMPLETE.json.gz"),
        "output": os.path.join(BASE, "JARVIS_2D", "RAW_JARVIS_2D_STRUCTURES.csv")
    }
}

COLUMNS = [
    "source_id",
    "formula",
    "n_atoms",
    "elements",
    "atomic_numbers",
    "positions",
    "cell",
    "pbc",
    "optb88vdw_bandgap_eV",
    "mbj_bandgap_eV",
    "hse_bandgap_eV",
    "formation_energy_peratom_eV",
    "ehull_eV",
    "optb88vdw_total_energy_eV",
    "magmom",
    "bulk_modulus_kv_GPa",
    "shear_modulus_gv_GPa",
    "avg_elec_mass",
    "avg_hole_mass",
    "exfoliation_energy",
    "dimensionality",
    "density",
    "spacegroup_number",
    "spacegroup_symbol",
    "crystal_system",
    "reference",
    "source"
]

ELEMENT_TO_Z = {
    "H": 1, "He": 2,
    "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25,
    "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
    "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36,
    "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42, "Tc": 43,
    "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48,
    "In": 49, "Sn": 50, "Sb": 51, "Te": 52, "I": 53, "Xe": 54,
    "Cs": 55, "Ba": 56, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60,
    "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66,
    "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71,
    "Hf": 72, "Ta": 73, "W": 74, "Re": 75, "Os": 76, "Ir": 77,
    "Pt": 78, "Au": 79, "Hg": 80, "Tl": 81, "Pb": 82, "Bi": 83,
    "Po": 84, "At": 85, "Rn": 86,
    "Fr": 87, "Ra": 88, "Ac": 89, "Th": 90, "Pa": 91, "U": 92,
    "Np": 93, "Pu": 94, "Am": 95, "Cm": 96, "Bk": 97, "Cf": 98,
    "Es": 99, "Fm": 100, "Md": 101, "No": 102, "Lr": 103,
    "Rf": 104, "Db": 105, "Sg": 106, "Bh": 107, "Hs": 108,
    "Mt": 109, "Ds": 110, "Rg": 111, "Cn": 112, "Nh": 113,
    "Fl": 114, "Mc": 115, "Lv": 116, "Ts": 117, "Og": 118
}

def clean_value(value):
    if value is None:
        return ""
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in {"", "na", "nan", "none", "null"}:
            return ""
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
    return value

def load_dataset(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)

def extract_record(record, source):
    atoms = record.get("atoms") or {}

    elements = atoms.get("elements") or []
    positions = atoms.get("coords") or []
    cell = atoms.get("lattice_mat") or []

    atomic_numbers = [
        ELEMENT_TO_Z.get(element, "")
        for element in elements
    ]

    n_atoms = record.get("nat")
    if n_atoms in [None, "", "na"]:
        n_atoms = len(elements)

    return {
        "source_id": clean_value(record.get("jid")),
        "formula": clean_value(record.get("formula")),
        "n_atoms": clean_value(n_atoms),
        "elements": json.dumps(elements, separators=(",", ":")),
        "atomic_numbers": json.dumps(atomic_numbers, separators=(",", ":")),
        "positions": json.dumps(positions, separators=(",", ":")),
        "cell": json.dumps(cell, separators=(",", ":")),
        "pbc": json.dumps([True, True, True], separators=(",", ":")),
        "optb88vdw_bandgap_eV": clean_value(record.get("optb88vdw_bandgap")),
        "mbj_bandgap_eV": clean_value(record.get("mbj_bandgap")),
        "hse_bandgap_eV": clean_value(record.get("hse_gap")),
        "formation_energy_peratom_eV": clean_value(record.get("formation_energy_peratom")),
        "ehull_eV": clean_value(record.get("ehull")),
        "optb88vdw_total_energy_eV": clean_value(record.get("optb88vdw_total_energy")),
        "magmom": clean_value(record.get("magmom_outcar")),
        "bulk_modulus_kv_GPa": clean_value(record.get("bulk_modulus_kv")),
        "shear_modulus_gv_GPa": clean_value(record.get("shear_modulus_gv")),
        "avg_elec_mass": clean_value(record.get("avg_elec_mass")),
        "avg_hole_mass": clean_value(record.get("avg_hole_mass")),
        "exfoliation_energy": clean_value(record.get("exfoliation_energy")),
        "dimensionality": clean_value(record.get("dimensionality")),
        "density": clean_value(record.get("density")),
        "spacegroup_number": clean_value(record.get("spg_number")),
        "spacegroup_symbol": clean_value(record.get("spg_symbol")),
        "crystal_system": clean_value(record.get("crys")),
        "reference": clean_value(record.get("reference")),
        "source": source
    }

def main():
    print("=" * 100)
    print("EXTRACTING STRUCTURE-PRESERVING RAW JARVIS DATASETS")
    print("=" * 100)

    for source, paths in DATASETS.items():
        print()
        print("=" * 100)
        print(source)
        print("=" * 100)

        print("Input :", paths["input"])
        print("Output:", paths["output"])

        records = load_dataset(paths["input"])

        print()
        print("Records detected:", len(records))

        structure_count = 0
        hse_count = 0
        mbj_count = 0
        opt_count = 0

        with open(paths["output"], "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()

            for i, record in enumerate(records, start=1):
                row = extract_record(record, source)

                if row["elements"] != "[]" and row["positions"] != "[]" and row["cell"] != "[]":
                    structure_count += 1

                if row["hse_bandgap_eV"] != "":
                    hse_count += 1

                if row["mbj_bandgap_eV"] != "":
                    mbj_count += 1

                if row["optb88vdw_bandgap_eV"] != "":
                    opt_count += 1

                writer.writerow(row)

                if i == 1 or i % 10000 == 0 or i == len(records):
                    print(
                        f"Processed {i}/{len(records)} | "
                        f"Structures: {structure_count} | "
                        f"OptB88: {opt_count} | "
                        f"MBJ: {mbj_count} | "
                        f"HSE: {hse_count}"
                    )

        print()
        print("COMPLETE")
        print("Rows:", len(records))
        print("Structures:", structure_count)
        print("OptB88 bandgaps:", opt_count)
        print("MBJ bandgaps:", mbj_count)
        print("HSE bandgaps:", hse_count)

    print()
    print("=" * 100)
    print("ALL JARVIS STRUCTURE-PRESERVING RAW DATASETS CREATED")
    print("=" * 100)

if __name__ == "__main__":
    main()
