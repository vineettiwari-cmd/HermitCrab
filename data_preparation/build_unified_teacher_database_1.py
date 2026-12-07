import os
import json
import hashlib
import numpy as np
import pandas as pd
BASE_DIR=os.path.dirname(os.path.abspath(__file__))
DATA_DIR=os.path.join(BASE_DIR,"STANDARDIZED_TEACHER_DATA")
INDEX_FILE=os.path.join(DATA_DIR,"UNIFIED_TIERED_TEACHER_MODELLING_INDEX.csv")
OUT_FILE=os.path.join(DATA_DIR,"UNIFIED_TIERED_TEACHER_DATASET.csv")
AUDIT_FILE=os.path.join(DATA_DIR,"UNIFIED_TIERED_TEACHER_DATASET_AUDIT.csv")
REQUIRED_STRUCTURAL=["source","source_id","formula","n_atoms","elements","atomic_numbers","positions","cell","pbc"]
DATASETS={
"C2DB":"STANDARDIZED_C2DB.csv",
"JARVIS_2D":"STANDARDIZED_JARVIS_2D.csv",
"JARVIS_3D":"STANDARDIZED_JARVIS_3D.csv",
"MATERIALS_PROJECT":"STANDARDIZED_MATERIALS_PROJECT.csv",
"SNUMAT":"STANDARDIZED_SNUMAT.csv",
"JARVIS_HALIDE_PEROVSKITES":"STANDARDIZED_JARVIS_halide_perovskites.csv"
}
def parse_json(value,name):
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
        raise ValueError(f"invalid_json_{name}:{e}")
def normalize_structure(row):
    elements=parse_json(row["elements"],"elements")
    atomic_numbers=parse_json(row["atomic_numbers"],"atomic_numbers")
    positions=parse_json(row["positions"],"positions")
    cell=parse_json(row["cell"],"cell")
    pbc=parse_json(row["pbc"],"pbc")
    n_atoms=int(row["n_atoms"])
    if n_atoms<=0:
        raise ValueError("invalid_n_atoms")
    if len(elements)!=n_atoms:
        raise ValueError("elements_length_mismatch")
    if len(atomic_numbers)!=n_atoms:
        raise ValueError("atomic_numbers_length_mismatch")
    if len(positions)!=n_atoms:
        raise ValueError("positions_length_mismatch")
    if len(cell)!=3 or any(len(v)!=3 for v in cell):
        raise ValueError("invalid_cell_shape")
    if len(pbc)!=3:
        raise ValueError("invalid_pbc_length")
    for i,p in enumerate(positions):
        if len(p)!=3:
            raise ValueError(f"invalid_position_shape_{i}")
    pos=np.asarray(positions,dtype=float)
    lattice=np.asarray(cell,dtype=float)
    if not np.isfinite(pos).all():
        raise ValueError("nonfinite_positions")
    if not np.isfinite(lattice).all():
        raise ValueError("nonfinite_cell")
    if not np.isfinite(np.asarray(atomic_numbers,dtype=float)).all():
        raise ValueError("nonfinite_atomic_numbers")
    det=float(np.linalg.det(lattice))
    if not np.isfinite(det) or abs(det)<1e-12:
        raise ValueError("invalid_cell_determinant")
    normalized={
        "elements":[str(x) for x in elements],
        "atomic_numbers":[int(x) for x in atomic_numbers],
        "positions":[[float(round(v,10)) for v in p] for p in pos.tolist()],
        "cell":[[float(round(v,10)) for v in vrow] for vrow in lattice.tolist()],
        "pbc":[bool(x) for x in pbc]
    }
    return normalized
def structure_key_from_normalized(structure):
    payload=json.dumps({
        "atomic_numbers":structure["atomic_numbers"],
        "positions":structure["positions"],
        "cell":structure["cell"],
        "pbc":structure["pbc"]
    },sort_keys=True,separators=(",",":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
def load_structure_dataset(dataset,file_name):
    path=os.path.join(DATA_DIR,file_name)
    print("="*100)
    print(f"LOADING {dataset}")
    print("="*100)
    df=pd.read_csv(path,low_memory=False)
    print(f"Rows loaded: {len(df):,}")
    print(f"Columns loaded: {len(df.columns):,}")
    missing=[c for c in REQUIRED_STRUCTURAL if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset} missing required structural columns: {missing}")
    df=df.copy()
    df["source"]=df["source"].astype(str).str.strip()
    df["source_id"]=df["source_id"].astype(str).str.strip()
    df["formula"]=df["formula"].astype(str).str.strip()
    invalid=[]
    structure_keys=[]
    total=len(df)
    for i,(idx,row) in enumerate(df.iterrows(),1):
        try:
            structure=normalize_structure(row)
            structure_keys.append(structure_key_from_normalized(structure))
        except Exception as e:
            structure_keys.append(None)
            invalid.append({
                "dataset":dataset,
                "row_index":idx,
                "source_id":row.get("source_id",None),
                "reason":str(e)
            })
        if i%5000==0 or i==total:
            print(f"Processed {i:,}/{total:,} | valid={i-len(invalid):,} | invalid={len(invalid):,}")
    df["structure_key"]=structure_keys
    if invalid:
        invalid_file=os.path.join(DATA_DIR,f"{dataset}_UNIFIED_STRUCTURE_FAILURES.csv")
        pd.DataFrame(invalid).to_csv(invalid_file,index=False)
        raise ValueError(f"{dataset} contains {len(invalid)} invalid standardized structures. See {invalid_file}")
    duplicate_rows=int(df.duplicated("structure_key",keep=False).sum())
    duplicate_groups=int(df.loc[df.duplicated("structure_key",keep=False),"structure_key"].nunique())
    print(f"Duplicate structure-key rows: {duplicate_rows:,}")
    print(f"Duplicate structure-key groups: {duplicate_groups:,}")
    if duplicate_rows:
        print("WARNING: Duplicate structures retained. No structural deduplication is performed.")
    duplicate_source_keys=int(df.duplicated(["source","source_id"],keep=False).sum())
    print(f"Duplicate source/source_id rows: {duplicate_source_keys:,}")
    if duplicate_source_keys:
        print("WARNING: Duplicate source/source_id rows retained. Teacher records are resolved using dataset, source_id, tier, method and label metadata.")
    return df
def build_lookup(df,dataset):
    lookup={}
    duplicate_ids=[]
    for _,row in df.iterrows():
        source_id=str(row["source_id"]).strip()
        key=(dataset,source_id)
        if key in lookup:
            duplicate_ids.append(key)
        else:
            lookup[key]=row.to_dict()
    if duplicate_ids:
        print(f"{dataset}: {len(duplicate_ids):,} repeated source_id rows detected.")
        print("These rows are retained only if they are structurally identical; the first structural record is used for label-index attachment.")
    return lookup
def validate_index(index):
    required=["dataset","source_id","tier","label_method","label_column","bandgap_eV"]
    missing=[c for c in required if c not in index.columns]
    if missing:
        raise ValueError(f"Modelling index missing columns: {missing}")
    index=index.copy()
    for c in ["dataset","source_id","tier","label_method","label_column"]:
        index[c]=index[c].astype(str).str.strip()
    index["bandgap_eV"]=pd.to_numeric(index["bandgap_eV"],errors="coerce")
    bad=index["bandgap_eV"].isna().sum()
    if bad:
        raise ValueError(f"Modelling index contains {bad} nonnumeric bandgap labels")
    allowed={"TIER_1","TIER_2","TIER_3"}
    unexpected=set(index["tier"].dropna().unique())-allowed
    if unexpected:
        raise ValueError(f"Unexpected tier values: {sorted(unexpected)}")
    dup=int(index.duplicated(["dataset","source_id","tier","label_method","label_column"],keep=False).sum())
    print(f"Duplicate teacher-key rows in modelling index: {dup:,}")
    if dup:
        raise ValueError("Modelling index contains duplicate teacher keys")
    return index
def main():
    print("="*100)
    print("BUILDING UNIFIED TIERED TEACHER DATASET")
    print("="*100)
    print("Loading modelling index")
    index=pd.read_csv(INDEX_FILE,low_memory=False)
    print(f"Teacher records loaded: {len(index):,}")
    index=validate_index(index)
    structures={}
    audits=[]
    for dataset,file_name in DATASETS.items():
        df=load_structure_dataset(dataset,file_name)
        structures[dataset]=df
        audits.append({
            "dataset":dataset,
            "structure_rows":len(df),
            "structure_columns":len(df.columns),
            "unique_structure_keys":df["structure_key"].nunique(),
            "duplicate_structure_rows":int(df.duplicated("structure_key",keep=False).sum()),
            "duplicate_structure_groups":int(df.loc[df.duplicated("structure_key",keep=False),"structure_key"].nunique()),
            "duplicate_source_id_rows":int(df.duplicated(["source","source_id"],keep=False).sum())
        })
    print("="*100)
    print("ATTACHING STRUCTURES TO TEACHER LABEL RECORDS")
    print("="*100)
    output=[]
    missing_structure_records=[]
    for dataset,group in index.groupby("dataset",sort=False):
        if dataset not in structures:
            raise ValueError(f"Dataset {dataset} exists in modelling index but has no structure dataset")
        df=structures[dataset]
        grouped={}
        for _,row in df.iterrows():
            grouped.setdefault(str(row["source_id"]).strip(),[]).append(row.to_dict())
        print(f"{dataset}: attaching {len(group):,} teacher records")
        for _,label in group.iterrows():
            source_id=str(label["source_id"]).strip()
            candidates=grouped.get(source_id,[])
            if not candidates:
                missing_structure_records.append({
                    "dataset":dataset,
                    "source_id":source_id,
                    "tier":label["tier"],
                    "label_method":label["label_method"],
                    "label_column":label["label_column"],
                    "reason":"structure_not_found"
                })
                continue
            matching=candidates
            if len(candidates)>1:
                unique_keys={r["structure_key"] for r in candidates}
                if len(unique_keys)>1:
                    missing_structure_records.append({
                        "dataset":dataset,
                        "source_id":source_id,
                        "tier":label["tier"],
                        "label_method":label["label_method"],
                        "label_column":label["label_column"],
                        "reason":"ambiguous_multiple_structures_for_source_id"
                    })
                    continue
                matching=[candidates[0]]
            structure=matching[0]
            record=structure.copy()
            record["dataset"]=dataset
            record["tier"]=label["tier"]
            record["label_method"]=label["label_method"]
            record["label_column"]=label["label_column"]
            record["bandgap_eV"]=float(label["bandgap_eV"])
            output.append(record)
    if missing_structure_records:
        failure_file=os.path.join(DATA_DIR,"UNIFIED_TIERED_TEACHER_DATASET_JOIN_FAILURES.csv")
        pd.DataFrame(missing_structure_records).to_csv(failure_file,index=False)
        raise ValueError(f"{len(missing_structure_records)} teacher records could not be attached to structures. See {failure_file}")
    out=pd.DataFrame(output)
    expected=len(index)
    if len(out)!=expected:
        raise ValueError(f"Output row count mismatch: expected {expected:,}, got {len(out):,}")
    teacher_key=["dataset","source_id","tier","label_method","label_column"]
    duplicate_teacher=int(out.duplicated(teacher_key,keep=False).sum())
    if duplicate_teacher:
        raise ValueError(f"Unified dataset contains {duplicate_teacher} duplicate teacher-key rows")
    print("="*100)
    print("FINAL DATASET VALIDATION")
    print("="*100)
    print(f"Teacher records: {len(out):,}")
    print(f"Unique structural fingerprints: {out['structure_key'].nunique():,}")
    print(f"Tier 1: {(out['tier']=='TIER_1').sum():,}")
    print(f"Tier 2: {(out['tier']=='TIER_2').sum():,}")
    print(f"Tier 3: {(out['tier']=='TIER_3').sum():,}")
    print("\nDATASET × TIER")
    print(out.groupby(["dataset","tier"]).size().to_string())
    print("\nDATASET × TIER × METHOD")
    print(out.groupby(["dataset","tier","label_method"]).size().to_string())
    for c in REQUIRED_STRUCTURAL:
        missing=int(out[c].isna().sum())
        if missing:
            raise ValueError(f"Unified dataset has {missing} missing values in required column {c}")
    out.to_csv(OUT_FILE,index=False)
    audit=pd.DataFrame(audits)
    teacher_summary=out.groupby(["dataset","tier","label_method","label_column"],dropna=False).size().reset_index(name="teacher_records")
    teacher_summary["structure_rows"]=teacher_summary["dataset"].map(out.groupby("dataset")["structure_key"].nunique())
    audit=teacher_summary.merge(audit,on="dataset",how="left")
    audit.to_csv(AUDIT_FILE,index=False)
    print("="*100)
    print("BUILD COMPLETE")
    print("="*100)
    print(f"Rows written: {len(out):,}")
    print(f"Columns written: {len(out.columns):,}")
    print(f"Output: {OUT_FILE}")
    print(f"Audit: {AUDIT_FILE}")
if __name__=="__main__":
    main()
