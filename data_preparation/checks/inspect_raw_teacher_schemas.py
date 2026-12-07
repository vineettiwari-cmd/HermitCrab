import os
import pandas as pd

BASE = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/RAW_TEACHER_DATA"

FILES = {
    "C2DB": "RAW_C2DB.csv",
    "JARVIS_2D": "RAW_JARVIS_2D_STRUCTURES.csv",
    "JARVIS_3D": "RAW_JARVIS_3D_STRUCTURES.csv",
    "MATERIALS_PROJECT": "RAW_MATERIALS_PROJECT.csv",
}

print("=" * 120)
print("RAW TEACHER DATA — SCHEMA INSPECTION")
print("=" * 120)

for dataset, filename in FILES.items():

    path = os.path.join(BASE, filename)

    print("\n")
    print("=" * 120)
    print(dataset)
    print("=" * 120)
    print(f"FILE: {path}")
    print(f"SIZE: {os.path.getsize(path) / (1024**2):.2f} MB")

    df = pd.read_csv(path, nrows=10, low_memory=False)

    print("\nNUMBER OF COLUMNS:")
    print(len(df.columns))

    print("\nCOLUMNS:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i:3d}. {col}")

    print("\nINFERRED DTYPES:")
    for col in df.columns:
        print(f"{col:40s} -> {df[col].dtype}")

    print("\nNON-NULL VALUES IN FIRST 10 ROWS:")
    for col in df.columns:
        non_null = df[col].notna().sum()
        print(f"{col:40s} -> {non_null}/10")

    print("\nFIRST ROW:")
    print(df.iloc[0].to_dict())

print("\n")
print("=" * 120)
print("SCHEMA INSPECTION COMPLETE")
print("=" * 120)
