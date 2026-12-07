import os
import json
import glob
import pandas as pd

BASE = str(__import__('pathlib').Path(__file__).resolve().parents[0]) + "/"
RAW_DIR = os.path.join(BASE, "MaterialsProject_raw")
PAGES_DIR = os.path.join(RAW_DIR, "pages")

OUTPUT_CSV = os.path.join(
    RAW_DIR,
    "RAW_MATERIALS_PROJECT.csv"
)

REQUIRED_FIELDS = [
    "material_id",
    "formula_pretty",
    "structure",
    "band_gap",
    "formation_energy_per_atom",
    "energy_above_hull",
    "is_stable",
    "density",
    "nsites",
    "symmetry",
    "volume",
]

def get_value(record, key, default=None):
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)

def serialize_structure(structure):
    if structure is None:
        return None

    if hasattr(structure, "as_dict"):
        structure = structure.as_dict()

    if isinstance(structure, str):
        return structure

    return json.dumps(
        structure,
        separators=(",", ":")
    )

def serialize_object(value):
    if value is None:
        return None

    if hasattr(value, "as_dict"):
        value = value.as_dict()

    if isinstance(value, str):
        return value

    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            separators=(",", ":")
        )

    return value

def load_page(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):

        for key in [
            "records",
            "data",
            "docs",
            "results",
        ]:
            if key in data and isinstance(data[key], list):
                return data[key]

    raise RuntimeError(
        f"Could not identify record list in {path}"
    )

print("=" * 80)
print("COMBINING RAW MATERIALS PROJECT PAGES")
print("=" * 80)

page_files = sorted(
    glob.glob(
        os.path.join(PAGES_DIR, "*.json")
    )
)

if not page_files:
    raise RuntimeError(
        f"No JSON page files found in:\n{PAGES_DIR}"
    )

print(f"Pages found: {len(page_files)}")

rows = []
failed_pages = []

for i, path in enumerate(page_files, start=1):

    try:

        records = load_page(path)

        for record in records:

            row = {}

            row["material_id"] = get_value(
                record,
                "material_id"
            )

            row["formula_pretty"] = get_value(
                record,
                "formula_pretty"
            )

            row["structure"] = serialize_structure(
                get_value(
                    record,
                    "structure"
                )
            )

            row["band_gap"] = get_value(
                record,
                "band_gap"
            )

            row["formation_energy_per_atom"] = get_value(
                record,
                "formation_energy_per_atom"
            )

            row["energy_above_hull"] = get_value(
                record,
                "energy_above_hull"
            )

            row["is_stable"] = get_value(
                record,
                "is_stable"
            )

            row["density"] = get_value(
                record,
                "density"
            )

            row["nsites"] = get_value(
                record,
                "nsites"
            )

            row["symmetry"] = serialize_object(
                get_value(
                    record,
                    "symmetry"
                )
            )

            row["volume"] = get_value(
                record,
                "volume"
            )

            rows.append(row)

        print(
            f"[{i}/{len(page_files)}] "
            f"{os.path.basename(path)} "
            f"| records: {len(records)} "
            f"| cumulative: {len(rows)}"
        )

    except Exception as e:

        failed_pages.append({
            "page": path,
            "error": str(e),
        })

        print(
            f"FAILED: {path}\n"
            f"{e}"
        )

if failed_pages:

    print("\n" + "=" * 80)
    print("FAILED PAGES DETECTED")
    print("=" * 80)

    for item in failed_pages:
        print(item["page"])
        print(item["error"])

    raise RuntimeError(
        "Stopping because one or more pages "
        "could not be read."
    )

print("\n" + "=" * 80)
print("BUILDING DATAFRAME")
print("=" * 80)

df = pd.DataFrame(rows)

print(f"Total loaded records: {len(df)}")

if "material_id" not in df.columns:
    raise RuntimeError(
        "material_id column was not created."
    )

missing_ids = (
    df["material_id"]
    .isna()
    .sum()
)

print(f"Missing material IDs: {missing_ids}")

if missing_ids > 0:

    raise RuntimeError(
        "Records with missing material_id detected."
    )

duplicate_ids = (
    df["material_id"]
    .duplicated()
    .sum()
)

print(f"Duplicate material IDs: {duplicate_ids}")

print("\nRemoving duplicate material IDs...")

df = (
    df
    .drop_duplicates(
        subset=["material_id"],
        keep="first"
    )
    .reset_index(drop=True)
)

print(
    f"Records after ID deduplication: "
    f"{len(df)}"
)

print("\nChecking structure availability...")

structure_text = (
    df["structure"]
    .astype("string")
    .str.strip()
)

invalid_structures = (
    structure_text.isna()
    | structure_text.eq("")
    | structure_text.str.lower().isin([
        "nan",
        "none",
        "null",
    ])
)

structure_count = (
    ~invalid_structures
).sum()

print(
    f"Structures available: "
    f"{structure_count}/{len(df)}"
)

print("\nSaving CSV...")

df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\n" + "=" * 80)
print("RAW MATERIALS PROJECT CSV CREATED")
print("=" * 80)

print(f"Output: {OUTPUT_CSV}")
print(f"Rows: {len(df)}")
print(
    f"Unique material IDs: "
    f"{df['material_id'].nunique()}"
)
print(
    f"Structures available: "
    f"{structure_count}/{len(df)}"
)
print(f"Columns: {len(df.columns)}")

print("\nColumn list:")

for col in df.columns:
    print(f"  {col}")

print("\nDone.")
