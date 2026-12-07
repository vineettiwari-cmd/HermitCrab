import pandas as pd
import os

BASE = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/RAW_TEACHER_DATA"

JARVIS_3D = os.path.join(BASE, "RAW_JARVIS_3D_STRUCTURES.csv")
JARVIS_2D = os.path.join(BASE, "RAW_JARVIS_2D_STRUCTURES.csv")
C2DB = os.path.join(BASE, "RAW_C2DB.csv")


def valid(x):
    """
    True only for an actual numeric value.
    Treat NaN, empty strings and textual placeholders as missing.
    """
    if pd.isna(x):
        return False

    if isinstance(x, str):
        x = x.strip().lower()
        if x in ("", "na", "nan", "none", "null"):
            return False

    try:
        return pd.notna(float(x))
    except (ValueError, TypeError):
        return False


def audit_jarvis(path, dataset_name):
    print("\n" + "=" * 100)
    print(f"JARVIS FIDELITY OVERLAP AUDIT — {dataset_name}")
    print("=" * 100)

    df = pd.read_csv(path)

    opt = df["optb88vdw_bandgap_eV"].apply(valid)
    mbj = df["mbj_bandgap_eV"].apply(valid)
    hse = df["hse_bandgap_eV"].apply(valid)

    categories = {
        "OptB88 only": opt & ~mbj & ~hse,
        "OptB88 + MBJ": opt & mbj & ~hse,
        "OptB88 + HSE": opt & ~mbj & hse,
        "OptB88 + MBJ + HSE": opt & mbj & hse,
    }

    print(f"\nTotal records: {len(df):,}\n")

    total_classified = 0

    for name, mask in categories.items():
        count = int(mask.sum())
        total_classified += count
        pct = (count / len(df)) * 100

        print(f"{name:<30} {count:>10,}   ({pct:6.2f}%)")

    print("-" * 100)
    print(f"{'Classified above':<30} {total_classified:>10,}")

    print("\nINDIVIDUAL LABEL AVAILABILITY")
    print(f"OptB88: {opt.sum():,}")
    print(f"MBJ:    {mbj.sum():,}")
    print(f"HSE:    {hse.sum():,}")

    print("\nOTHER COMBINATIONS / CHECK")
    other = ~(opt & (
        (~mbj & ~hse) |
        (mbj & ~hse) |
        (~mbj & hse) |
        (mbj & hse)
    ))

    print(f"Records not covered by requested categories: {other.sum():,}")


def audit_c2db(path):
    print("\n" + "=" * 100)
    print("C2DB FIDELITY OVERLAP AUDIT")
    print("=" * 100)

    df = pd.read_csv(path)

    dft = df["gap"].apply(valid)
    hse = df["gap_hse"].apply(valid)
    gw = df["gap_gw"].apply(valid)

    categories = {
        "DFT only": dft & ~hse & ~gw,
        "DFT + HSE": dft & hse & ~gw,
        "DFT + GW": dft & ~hse & gw,
        "DFT + HSE + GW": dft & hse & gw,
    }

    print(f"\nTotal records: {len(df):,}\n")

    total_classified = 0

    for name, mask in categories.items():
        count = int(mask.sum())
        total_classified += count
        pct = (count / len(df)) * 100

        print(f"{name:<30} {count:>10,}   ({pct:6.2f}%)")

    print("-" * 100)
    print(f"{'Classified above':<30} {total_classified:>10,}")

    print("\nINDIVIDUAL LABEL AVAILABILITY")
    print(f"DFT: {dft.sum():,}")
    print(f"HSE: {hse.sum():,}")
    print(f"GW:  {gw.sum():,}")

    print("\nADDITIONAL COMBINATIONS")

    print(
        f"HSE only: "
        f"{((~dft) & hse & (~gw)).sum():,}"
    )

    print(
        f"GW only: "
        f"{((~dft) & (~hse) & gw).sum():,}"
    )

    print(
        f"HSE + GW without DFT: "
        f"{((~dft) & hse & gw).sum():,}"
    )

    print(
        f"No bandgap label: "
        f"{((~dft) & (~hse) & (~gw)).sum():,}"
    )


# ======================================================================
# RUN AUDITS
# ======================================================================

audit_jarvis(JARVIS_3D, "JARVIS 3D")

audit_jarvis(JARVIS_2D, "JARVIS 2D")

audit_c2db(C2DB)

print("\n" + "=" * 100)
print("FIDELITY OVERLAP AUDIT COMPLETE")
print("=" * 100)
