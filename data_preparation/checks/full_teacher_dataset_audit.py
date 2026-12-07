import os
import json
import math
import hashlib
import numpy as np
import pandas as pd

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
DATA_DIR=os.path.join(BASE_DIR,"STANDARDIZED_TEACHER_DATA")
INPUT_FILE=os.path.join(DATA_DIR,"UNIFIED_TIERED_TEACHER_DATASET.csv")

REPORT_FILE=os.path.join(DATA_DIR,"UNIFIED_TEACHER_DATASET_FINAL_AUDIT_REPORT.txt")
SUMMARY_FILE=os.path.join(DATA_DIR,"UNIFIED_TEACHER_DATASET_FINAL_SUMMARY.csv")
SCHEMA_FILE=os.path.join(DATA_DIR,"UNIFIED_TEACHER_DATASET_SCHEMA_AUDIT.csv")
STRUCTURE_FILE=os.path.join(DATA_DIR,"UNIFIED_TEACHER_DATASET_STRUCTURE_AUDIT.csv")
LABEL_FILE=os.path.join(DATA_DIR,"UNIFIED_TEACHER_DATASET_LABEL_AUDIT.csv")
DUPLICATE_FILE=os.path.join(DATA_DIR,"UNIFIED_TEACHER_DATASET_DUPLICATE_AUDIT.csv")
CELL_FILE=os.path.join(DATA_DIR,"UNIFIED_TEACHER_DATASET_CELL_SIZE_AUDIT.csv")
INVALID_FILE=os.path.join(DATA_DIR,"UNIFIED_TEACHER_DATASET_INVALID_ROWS.csv")
LARGEST_FILE=os.path.join(DATA_DIR,"UNIFIED_TEACHER_DATASET_LARGEST_STRUCTURES.csv")

REQUIRED_COLUMNS=[
    "source",
    "source_id",
    "formula",
    "n_atoms",
    "elements",
    "atomic_numbers",
    "positions",
    "cell",
    "pbc",
    "dataset",
    "tier",
    "label_method",
    "label_column",
    "bandgap_eV"
]

STRUCTURAL_COLUMNS=[
    "elements",
    "atomic_numbers",
    "positions",
    "cell",
    "pbc"
]

TEACHER_KEY=[
    "dataset",
    "source_id",
    "tier",
    "label_method",
    "label_column"
]

VALID_TIERS={
    "TIER_1",
    "TIER_2",
    "TIER_3"
}

PERIODIC_TABLE={
    1:"H",2:"He",3:"Li",4:"Be",5:"B",6:"C",7:"N",8:"O",9:"F",10:"Ne",
    11:"Na",12:"Mg",13:"Al",14:"Si",15:"P",16:"S",17:"Cl",18:"Ar",
    19:"K",20:"Ca",21:"Sc",22:"Ti",23:"V",24:"Cr",25:"Mn",26:"Fe",
    27:"Co",28:"Ni",29:"Cu",30:"Zn",31:"Ga",32:"Ge",33:"As",34:"Se",
    35:"Br",36:"Kr",37:"Rb",38:"Sr",39:"Y",40:"Zr",41:"Nb",42:"Mo",
    43:"Tc",44:"Ru",45:"Rh",46:"Pd",47:"Ag",48:"Cd",49:"In",50:"Sn",
    51:"Sb",52:"Te",53:"I",54:"Xe",55:"Cs",56:"Ba",57:"La",58:"Ce",
    59:"Pr",60:"Nd",61:"Pm",62:"Sm",63:"Eu",64:"Gd",65:"Tb",66:"Dy",
    67:"Ho",68:"Er",69:"Tm",70:"Yb",71:"Lu",72:"Hf",73:"Ta",74:"W",
    75:"Re",76:"Os",77:"Ir",78:"Pt",79:"Au",80:"Hg",81:"Tl",82:"Pb",
    83:"Bi",84:"Po",85:"At",86:"Rn",87:"Fr",88:"Ra",89:"Ac",90:"Th",
    91:"Pa",92:"U",93:"Np",94:"Pu",95:"Am",96:"Cm",97:"Bk",98:"Cf",
    99:"Es",100:"Fm",101:"Md",102:"No",103:"Lr",104:"Rf",105:"Db",
    106:"Sg",107:"Bh",108:"Hs",109:"Mt",110:"Ds",111:"Rg",112:"Cn",
    113:"Nh",114:"Fl",115:"Mc",116:"Lv",117:"Ts",118:"Og"
}

def safe_json(value,name):
    if isinstance(value,(list,dict)):
        return value
    if pd.isna(value):
        raise ValueError(f"missing_{name}")
    value=str(value).strip()
    if not value:
        raise ValueError(f"empty_{name}")
    try:
        return json.loads(value)
    except Exception as e:
        raise ValueError(f"malformed_json_{name}:{str(e)}")

def finite_array(value,name):
    try:
        arr=np.asarray(value,dtype=float)
    except Exception:
        raise ValueError(f"nonnumeric_{name}")
    if not np.isfinite(arr).all():
        raise ValueError(f"nonfinite_{name}")
    return arr

def structure_fingerprint(elements,atomic_numbers,positions,cell,pbc):
    payload=json.dumps({
        "elements":elements,
        "atomic_numbers":atomic_numbers,
        "positions":positions,
        "cell":cell,
        "pbc":pbc
    },sort_keys=True,separators=(",",":"))
    return hashlib.sha256(payload.encode()).hexdigest()

def validate_structure(row):
    errors=[]
    try:
        n_atoms=int(row["n_atoms"])
    except Exception:
        return ["invalid_n_atoms"],None
    if n_atoms<=0:
        errors.append("n_atoms_not_positive")
    try:
        elements=safe_json(row["elements"],"elements")
    except Exception as e:
        return [str(e)],None
    try:
        atomic_numbers=safe_json(row["atomic_numbers"],"atomic_numbers")
    except Exception as e:
        return [str(e)],None
    try:
        positions=safe_json(row["positions"],"positions")
    except Exception as e:
        return [str(e)],None
    try:
        cell=safe_json(row["cell"],"cell")
    except Exception as e:
        return [str(e)],None
    try:
        pbc=safe_json(row["pbc"],"pbc")
    except Exception as e:
        return [str(e)],None
    if not isinstance(elements,list):
        errors.append("elements_not_list")
    if not isinstance(atomic_numbers,list):
        errors.append("atomic_numbers_not_list")
    if not isinstance(positions,list):
        errors.append("positions_not_list")
    if not isinstance(cell,list):
        errors.append("cell_not_list")
    if not isinstance(pbc,list):
        errors.append("pbc_not_list")
    if errors:
        return errors,None
    if len(elements)!=n_atoms:
        errors.append("elements_length_mismatch")
    if len(atomic_numbers)!=n_atoms:
        errors.append("atomic_numbers_length_mismatch")
    if len(positions)!=n_atoms:
        errors.append("positions_length_mismatch")
    if len(cell)!=3:
        errors.append("cell_row_count_not_3")
    if len(pbc)!=3:
        errors.append("pbc_length_not_3")
    for i,p in enumerate(positions):
        if not isinstance(p,list) or len(p)!=3:
            errors.append(f"position_{i}_not_xyz")
            break
    for i,v in enumerate(cell):
        if not isinstance(v,list) or len(v)!=3:
            errors.append(f"cell_vector_{i}_not_xyz")
            break
    if len(pbc)==3:
        for i,v in enumerate(pbc):
            if not isinstance(v,(bool,np.bool_)):
                errors.append(f"pbc_{i}_not_boolean")
                break
    try:
        pos_arr=finite_array(positions,"positions")
    except Exception as e:
        errors.append(str(e))
        pos_arr=None
    try:
        cell_arr=finite_array(cell,"cell")
    except Exception as e:
        errors.append(str(e))
        cell_arr=None
    try:
        z_arr=finite_array(atomic_numbers,"atomic_numbers")
    except Exception as e:
        errors.append(str(e))
        z_arr=None
    if z_arr is not None:
        if np.any(z_arr<1) or np.any(z_arr>118):
            errors.append("atomic_number_out_of_range")
        if np.any(np.abs(z_arr-np.round(z_arr))>1e-9):
            errors.append("atomic_number_not_integer")
    if len(elements)==len(atomic_numbers):
        for element,z in zip(elements,atomic_numbers):
            try:
                z_int=int(z)
                expected=PERIODIC_TABLE.get(z_int)
                if expected is None:
                    errors.append("unknown_atomic_number")
                    break
                if str(element).strip()!=expected:
                    errors.append("element_atomic_number_mismatch")
                    break
            except Exception:
                errors.append("invalid_atomic_number")
                break
    determinant=None
    if cell_arr is not None and cell_arr.shape==(3,3):
        determinant=float(np.linalg.det(cell_arr))
        if not math.isfinite(determinant):
            errors.append("nonfinite_cell_determinant")
        elif abs(determinant)<1e-12:
            errors.append("zero_cell_determinant")
    normalized=None
    if not errors:
        normalized={
            "elements":[str(x) for x in elements],
            "atomic_numbers":[int(x) for x in atomic_numbers],
            "positions":[[float(v) for v in p] for p in positions],
            "cell":[[float(v) for v in vrow] for vrow in cell],
            "pbc":[bool(x) for x in pbc],
            "determinant":determinant
        }
    return errors,normalized

def fmt(value):
    if isinstance(value,float):
        return f"{value:.6f}"
    return str(value)

def main():
    print("="*100)
    print("UNIFIED TIERED TEACHER DATASET — FINAL GNN READINESS AUDIT")
    print("="*100)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(INPUT_FILE)

    file_size=os.path.getsize(INPUT_FILE)

    print(f"Input: {INPUT_FILE}")
    print(f"File size: {file_size:,} bytes ({file_size/1024**2:.2f} MB)")
    print()
    print("Loading dataset...")

    df=pd.read_csv(INPUT_FILE,low_memory=False)

    print(f"Rows loaded: {len(df):,}")
    print(f"Columns loaded: {len(df.columns):,}")

    report=[]
    report.append("="*100)
    report.append("UNIFIED TIERED TEACHER DATASET — FINAL GNN READINESS AUDIT")
    report.append("="*100)
    report.append(f"Input file: {INPUT_FILE}")
    report.append(f"File size bytes: {file_size:,}")
    report.append(f"File size MB: {file_size/1024**2:.3f}")
    report.append(f"Rows: {len(df):,}")
    report.append(f"Columns: {len(df.columns):,}")

    schema_rows=[]

    print()
    print("="*100)
    print("SCHEMA AUDIT")
    print("="*100)

    missing_required=[c for c in REQUIRED_COLUMNS if c not in df.columns]

    for col in df.columns:
        schema_rows.append({
            "column":col,
            "dtype":str(df[col].dtype),
            "null_count":int(df[col].isna().sum()),
            "non_null_count":int(df[col].notna().sum()),
            "unique_count":int(df[col].nunique(dropna=True)),
            "required":col in REQUIRED_COLUMNS
        })

    print(f"Required columns: {len(REQUIRED_COLUMNS)}")
    print(f"Missing required columns: {len(missing_required)}")

    report.append("")
    report.append("SCHEMA AUDIT")
    report.append(f"Missing required columns: {missing_required}")

    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    pd.DataFrame(schema_rows).to_csv(SCHEMA_FILE,index=False)

    print()
    print("="*100)
    print("TEACHER KEY AUDIT")
    print("="*100)

    duplicate_teacher_rows=int(df.duplicated(TEACHER_KEY,keep=False).sum())
    duplicate_teacher_groups=int(df.loc[df.duplicated(TEACHER_KEY,keep=False)].groupby(TEACHER_KEY).ngroups)

    print(f"Duplicate teacher-key rows: {duplicate_teacher_rows:,}")
    print(f"Duplicate teacher-key groups: {duplicate_teacher_groups:,}")

    report.append("")
    report.append("TEACHER KEY AUDIT")
    report.append(f"Duplicate teacher-key rows: {duplicate_teacher_rows:,}")
    report.append(f"Duplicate teacher-key groups: {duplicate_teacher_groups:,}")

    print()
    print("="*100)
    print("STRUCTURAL VALIDATION")
    print("="*100)

    invalid_rows=[]
    structure_stats=[]
    fingerprints=[]

    total=len(df)
    valid_count=0

    for i,(idx,row) in enumerate(df.iterrows(),1):
        errors,structure=validate_structure(row)

        if errors:
            invalid_rows.append({
                "row_index":idx,
                "dataset":row.get("dataset"),
                "source":row.get("source"),
                "source_id":row.get("source_id"),
                "tier":row.get("tier"),
                "label_method":row.get("label_method"),
                "reason":";".join(errors)
            })
            fingerprints.append(None)
        else:
            fp=structure_fingerprint(
                structure["elements"],
                structure["atomic_numbers"],
                structure["positions"],
                structure["cell"],
                structure["pbc"]
            )

            fingerprints.append(fp)

            structure_stats.append({
                "row_index":idx,
                "dataset":row["dataset"],
                "source":row["source"],
                "source_id":row["source_id"],
                "tier":row["tier"],
                "n_atoms":int(row["n_atoms"]),
                "cell_determinant":structure["determinant"],
                "structure_key":fp
            })

            valid_count+=1

        if i%5000==0 or i==total:
            print(
                f"Processed {i:,}/{total:,} | "
                f"valid={valid_count:,} | "
                f"invalid={len(invalid_rows):,}"
            )

    df["audit_structure_key"]=fingerprints

    invalid_count=len(invalid_rows)

    print()
    print(f"Structurally valid: {valid_count:,}")
    print(f"Structurally invalid: {invalid_count:,}")

    report.append("")
    report.append("STRUCTURAL VALIDATION")
    report.append(f"Structurally valid: {valid_count:,}")
    report.append(f"Structurally invalid: {invalid_count:,}")
    report.append(f"Structural validity percentage: {100*valid_count/len(df):.8f}%")

    structure_df=pd.DataFrame(structure_stats)

    if invalid_rows:
        pd.DataFrame(invalid_rows).to_csv(INVALID_FILE,index=False)
    else:
        pd.DataFrame(columns=[
            "row_index",
            "dataset",
            "source",
            "source_id",
            "tier",
            "label_method",
            "reason"
        ]).to_csv(INVALID_FILE,index=False)

    if len(structure_df):
        n_atoms_stats={
            "minimum":int(structure_df["n_atoms"].min()),
            "maximum":int(structure_df["n_atoms"].max()),
            "mean":float(structure_df["n_atoms"].mean()),
            "median":float(structure_df["n_atoms"].median()),
            "p95":float(structure_df["n_atoms"].quantile(0.95)),
            "p99":float(structure_df["n_atoms"].quantile(0.99))
        }

        print()
        print("ATOM COUNT STATISTICS")
        for k,v in n_atoms_stats.items():
            print(f"{k}: {fmt(v)}")

        report.append("")
        report.append("ATOM COUNT STATISTICS")
        for k,v in n_atoms_stats.items():
            report.append(f"{k}: {fmt(v)}")

        print()
        print("STRUCTURAL RECORDS BY DATASET")
        dataset_structure_counts=structure_df.groupby("dataset").agg(
            teacher_records=("structure_key","size"),
            unique_structures=("structure_key","nunique"),
            min_atoms=("n_atoms","min"),
            max_atoms=("n_atoms","max"),
            mean_atoms=("n_atoms","mean")
        ).reset_index()

        print(dataset_structure_counts.to_string(index=False))

        report.append("")
        report.append("STRUCTURAL RECORDS BY DATASET")
        report.extend(dataset_structure_counts.to_string(index=False).splitlines())

        structure_df.to_csv(STRUCTURE_FILE,index=False)

        unique_structures=structure_df["structure_key"].nunique()
        duplicate_structure_rows=int(
            structure_df.duplicated("structure_key",keep=False).sum()
        )
        duplicate_structure_groups=int(
            structure_df.loc[
                structure_df.duplicated("structure_key",keep=False),
                "structure_key"
            ].nunique()
        )

        cross_dataset=structure_df.groupby("structure_key")["dataset"].nunique()
        cross_dataset_groups=int((cross_dataset>1).sum())

        print()
        print("STRUCTURAL DUPLICATE AUDIT")
        print(f"Unique structural fingerprints: {unique_structures:,}")
        print(f"Repeated structure rows: {duplicate_structure_rows:,}")
        print(f"Repeated structure groups: {duplicate_structure_groups:,}")
        print(f"Structures appearing in multiple datasets: {cross_dataset_groups:,}")

        report.append("")
        report.append("STRUCTURAL DUPLICATE AUDIT")
        report.append(f"Unique structural fingerprints: {unique_structures:,}")
        report.append(f"Repeated structure rows: {duplicate_structure_rows:,}")
        report.append(f"Repeated structure groups: {duplicate_structure_groups:,}")
        report.append(f"Structures appearing in multiple datasets: {cross_dataset_groups:,}")

        duplicate_summary=structure_df.groupby("structure_key").agg(
            records=("structure_key","size"),
            datasets=("dataset",lambda x:"|".join(sorted(set(map(str,x))))),
            source_ids=("source_id",lambda x:"|".join(sorted(set(map(str,x))))),
            tiers=("tier",lambda x:"|".join(sorted(set(map(str,x)))))
        ).reset_index()

        duplicate_summary=duplicate_summary[
            duplicate_summary["records"]>1
        ].sort_values(
            ["records","datasets"],
            ascending=[False,True]
        )

        duplicate_summary.to_csv(DUPLICATE_FILE,index=False)

        largest=structure_df.sort_values(
            "n_atoms",
            ascending=False
        ).head(100)

        largest.to_csv(LARGEST_FILE,index=False)

    print()
    print("="*100)
    print("LABEL AUDIT")
    print("="*100)

    df["bandgap_eV_numeric"]=pd.to_numeric(
        df["bandgap_eV"],
        errors="coerce"
    )

    nonnumeric_labels=int(df["bandgap_eV_numeric"].isna().sum())
    negative_labels=int((df["bandgap_eV_numeric"]<0).sum())

    tier_counts=df["tier"].value_counts(dropna=False)
    unexpected_tiers=sorted(
        set(df["tier"].dropna().astype(str))-VALID_TIERS
    )

    print("TIER DISTRIBUTION")
    print(tier_counts.to_string())

    print()
    print(f"Nonnumeric bandgap labels: {nonnumeric_labels:,}")
    print(f"Negative bandgap labels: {negative_labels:,}")
    print(f"Unexpected tier names: {unexpected_tiers}")

    label_summary=df.groupby(
        ["dataset","tier","label_method","label_column"],
        dropna=False
    ).agg(
        records=("bandgap_eV_numeric","size"),
        nonnull_labels=("bandgap_eV_numeric","count"),
        min_bandgap_eV=("bandgap_eV_numeric","min"),
        max_bandgap_eV=("bandgap_eV_numeric","max"),
        mean_bandgap_eV=("bandgap_eV_numeric","mean"),
        median_bandgap_eV=("bandgap_eV_numeric","median")
    ).reset_index()

    print()
    print(label_summary.to_string(index=False))

    label_summary.to_csv(LABEL_FILE,index=False)

    report.append("")
    report.append("LABEL AUDIT")
    report.append("TIER DISTRIBUTION")
    report.extend(tier_counts.to_string().splitlines())
    report.append(f"Nonnumeric bandgap labels: {nonnumeric_labels:,}")
    report.append(f"Negative bandgap labels: {negative_labels:,}")
    report.append(f"Unexpected tier names: {unexpected_tiers}")
    report.append("")
    report.append("DATASET × TIER × METHOD")
    report.extend(label_summary.to_string(index=False).splitlines())

    print()
    print("="*100)
    print("SERIALIZED CELL SIZE AUDIT")
    print("="*100)

    cell_rows=[]

    for col in df.columns:
        if col in STRUCTURAL_COLUMNS or df[col].dtype=="object":
            lengths=df[col].fillna("").astype(str).str.len()

            max_idx=lengths.idxmax()

            cell_rows.append({
                "column":col,
                "max_characters":int(lengths.loc[max_idx]),
                "mean_characters":float(lengths.mean()),
                "median_characters":float(lengths.median()),
                "p99_characters":float(lengths.quantile(0.99)),
                "row_index":int(max_idx),
                "dataset":df.loc[max_idx,"dataset"] if "dataset" in df.columns else None,
                "source_id":df.loc[max_idx,"source_id"] if "source_id" in df.columns else None
            })

    cell_df=pd.DataFrame(cell_rows).sort_values(
        "max_characters",
        ascending=False
    )

    print(cell_df.to_string(index=False))

    cell_df.to_csv(CELL_FILE,index=False)

    report.append("")
    report.append("SERIALIZED CELL SIZE AUDIT")
    report.extend(cell_df.to_string(index=False).splitlines())

    print()
    print("="*100)
    print("NULL AUDIT")
    print("="*100)

    nulls=df[REQUIRED_COLUMNS].isna().sum().sort_values(
        ascending=False
    )

    print(nulls.to_string())

    report.append("")
    report.append("NULL AUDIT")
    report.extend(nulls.to_string().splitlines())

    print()
    print("="*100)
    print("FINAL GNN READINESS SUMMARY")
    print("="*100)

    tier1=int((df["tier"]=="TIER_1").sum())
    tier2=int((df["tier"]=="TIER_2").sum())
    tier3=int((df["tier"]=="TIER_3").sum())

    summary={
        "total_teacher_records":len(df),
        "structurally_valid_records":valid_count,
        "structurally_invalid_records":invalid_count,
        "structural_validity_percent":100*valid_count/len(df),
        "unique_structures":structure_df["structure_key"].nunique() if len(structure_df) else 0,
        "duplicate_teacher_key_rows":duplicate_teacher_rows,
        "tier_1_records":tier1,
        "tier_2_records":tier2,
        "tier_3_records":tier3,
        "nonnumeric_bandgap_labels":nonnumeric_labels,
        "negative_bandgap_labels":negative_labels,
        "unexpected_tier_count":len(unexpected_tiers),
        "file_size_mb":file_size/1024**2
    }

    for k,v in summary.items():
        print(f"{k}: {fmt(v)}")
        report.append(f"{k}: {fmt(v)}")

    pd.DataFrame(
        [{"metric":k,"value":v} for k,v in summary.items()]
    ).to_csv(SUMMARY_FILE,index=False)

    with open(REPORT_FILE,"w",encoding="utf-8") as f:
        f.write("\n".join(report))

    print()
    print("="*100)
    print("OUTPUT FILES")
    print("="*100)
    print(os.path.basename(REPORT_FILE))
    print(os.path.basename(SUMMARY_FILE))
    print(os.path.basename(SCHEMA_FILE))
    print(os.path.basename(STRUCTURE_FILE))
    print(os.path.basename(LABEL_FILE))
    print(os.path.basename(DUPLICATE_FILE))
    print(os.path.basename(CELL_FILE))
    print(os.path.basename(INVALID_FILE))
    print(os.path.basename(LARGEST_FILE))

if __name__=="__main__":
    main()
