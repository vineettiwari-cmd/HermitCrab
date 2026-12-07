import os
import json
import gzip
import math

BASE = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/"

FILES = {
    "JARVIS_3D": os.path.join(
        BASE,
        "JARVIS_3D",
        "RAW_JARVIS_3D_COMPLETE.json.gz"
    ),
    "JARVIS_2D": os.path.join(
        BASE,
        "JARVIS_2D",
        "RAW_JARVIS_2D_COMPLETE.json.gz"
    ),
}

def load_json_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)

def valid_value(value):
    if value is None:
        return False

    if isinstance(value, str):
        return value.strip() != ""

    return True

def inspect_atoms(atoms):
    result = {
        "present": False,
        "is_dict": False,
        "has_lattice_mat": False,
        "has_coords": False,
        "has_elements": False,
        "valid": False,
    }

    if not valid_value(atoms):
        return result

    result["present"] = True

    if not isinstance(atoms, dict):
        return result

    result["is_dict"] = True

    result["has_lattice_mat"] = (
        "lattice_mat" in atoms
        and valid_value(atoms.get("lattice_mat"))
    )

    result["has_coords"] = (
        "coords" in atoms
        and valid_value(atoms.get("coords"))
    )

    result["has_elements"] = (
        "elements" in atoms
        and valid_value(atoms.get("elements"))
    )

    result["valid"] = (
        result["has_lattice_mat"]
        and result["has_coords"]
        and result["has_elements"]
    )

    return result

def main():
    print("=" * 80)
    print("RAW JARVIS STRUCTURE AUDIT")
    print("=" * 80)

    for name, path in FILES.items():
        print("\n" + "=" * 80)
        print(name)
        print("=" * 80)

        if not os.path.exists(path):
            print(f"MISSING: {path}")
            continue

        records = load_json_gz(path)

        total = len(records)

        jid_count = 0
        formula_count = 0
        atoms_present = 0
        atoms_dict = 0
        lattice_count = 0
        coords_count = 0
        elements_count = 0
        structurally_complete = 0

        unique_jids = set()

        all_keys = set()

        for record in records:
            all_keys.update(record.keys())

            jid = record.get("jid")

            if valid_value(jid):
                jid_count += 1
                unique_jids.add(str(jid))

            formula = (
                record.get("formula")
                or record.get("formula_reduced")
                or record.get("chemical_formula")
            )

            if valid_value(formula):
                formula_count += 1

            info = inspect_atoms(
                record.get("atoms")
            )

            atoms_present += int(info["present"])
            atoms_dict += int(info["is_dict"])
            lattice_count += int(info["has_lattice_mat"])
            coords_count += int(info["has_coords"])
            elements_count += int(info["has_elements"])
            structurally_complete += int(info["valid"])

        print(f"Total records                : {total}")
        print(f"Records with JID             : {jid_count}")
        print(f"Unique JIDs                  : {len(unique_jids)}")
        print(f"Records with formula         : {formula_count}")
        print(f"Records with atoms           : {atoms_present}")
        print(f"Atoms stored as dictionaries : {atoms_dict}")
        print(f"Atoms with lattice_mat       : {lattice_count}")
        print(f"Atoms with coords            : {coords_count}")
        print(f"Atoms with elements          : {elements_count}")
        print(f"Structurally complete        : {structurally_complete}")

        print("\nTOP-LEVEL RAW KEYS:")
        for key in sorted(all_keys):
            print(f"  {key}")

        if len(unique_jids) != jid_count:
            print(
                "\nWARNING: Duplicate JIDs detected."
            )

        if structurally_complete != total:
            print(
                "\nWARNING: Not every record has a complete "
                "atoms payload."
            )
        else:
            print(
                "\nSUCCESS: Every raw record contains a "
                "complete structure payload."
            )

    print("\n" + "=" * 80)
    print("RAW JARVIS AUDIT COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
