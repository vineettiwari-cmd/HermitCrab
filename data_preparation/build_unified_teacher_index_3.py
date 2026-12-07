import os
import pandas as pd
BASE=str(__import__('pathlib').Path(__file__).resolve().parents[0]) + "/STANDARDIZED_TEACHER_DATA"
SNUMAT_FILE=os.path.join(BASE,"STANDARDIZED_SNUMAT.csv")
HALIDE_FILE=os.path.join(BASE,"STANDARDIZED_JARVIS_halide_perovskites.csv")
OUT=os.path.join(BASE,"UNIFIED_TIERED_TEACHER_MODELLING_INDEX.csv")
AUDIT=os.path.join(BASE,"UNIFIED_TIERED_TEACHER_MODELLING_INDEX_AUDIT.csv")
FILES={
"C2DB":"STANDARDIZED_C2DB.csv",
"JARVIS_2D":"STANDARDIZED_JARVIS_2D.csv",
"JARVIS_3D":"STANDARDIZED_JARVIS_3D.csv",
"MATERIALS_PROJECT":"STANDARDIZED_MATERIALS_PROJECT.csv",
"SNUMAT":"STANDARDIZED_SNUMAT.csv",
"JARVIS_HALIDE_PEROVSKITES":"STANDARDIZED_JARVIS_halide_perovskites.csv"
}
def normalize_tiers(path,dataset):
    print("\n"+"="*100)
    print(f"NORMALIZING {dataset}")
    print("="*100)
    df=pd.read_csv(path)
    print(f"Rows loaded: {len(df):,}")
    if "tier" not in df.columns:
        if "fidelity" not in df.columns:
            raise ValueError(f"{dataset} has neither tier nor fidelity column")
        df=df.rename(columns={"fidelity":"tier"})
        print("Renamed fidelity -> tier")
    print("\nTier values before:")
    print(df["tier"].value_counts(dropna=False).to_string())
    normalized=df["tier"].astype(str).str.strip().str.upper()
    mapping={
        "TIER1_LOW":"TIER_1",
        "TIER_1_LOW":"TIER_1",
        "TIER_1":"TIER_1",
        "TIER1":"TIER_1",
        "TIER3_HIGH":"TIER_3",
        "TIER_3_HIGH":"TIER_3",
        "TIER_3":"TIER_3",
        "TIER3":"TIER_3"
    }
    df["tier"]=normalized.map(mapping)
    if df["tier"].isna().any():
        bad=sorted(normalized[df["tier"].isna()].unique())
        raise ValueError(f"{dataset} contains unexpected tier values: {bad}")
    print("\nTier values after:")
    print(df["tier"].value_counts(dropna=False).to_string())
    df.to_csv(path,index=False)
    print(f"\nOverwritten: {path}")
    return df
def make_record(row,dataset,tier,method,label_column,value):
    if pd.isna(value):
        return None
    try:
        value=float(value)
    except Exception:
        return None
    if pd.isna(value):
        return None
    source_id=str(row["source_id"]).strip()
    return {
        "source":str(row["source"]).strip(),
        "source_id":source_id,
        "dataset":dataset,
        "tier":tier,
        "label_method":method,
        "label_column":label_column,
        "bandgap_eV":value
    }
def add_standard_labels(df,dataset,specs,records):
    for _,row in df.iterrows():
        for tier,method,column in specs:
            if column in df.columns:
                rec=make_record(row,dataset,tier,method,column,row[column])
                if rec is not None:
                    records.append(rec)
def process_snumat(df,records):
    required=["tier","source_id"]
    missing=[c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"SNUMAT missing columns: {missing}")
    for _,row in df.iterrows():
        tier=row["tier"]
        if tier=="TIER_1":
            if "Band_gap_GGA" not in df.columns:
                raise ValueError("SNUMAT missing Band_gap_GGA")
            rec=make_record(row,"SNUMAT","TIER_1","GGA","Band_gap_GGA",row["Band_gap_GGA"])
        elif tier=="TIER_3":
            if "Band_gap_HSE" not in df.columns:
                raise ValueError("SNUMAT missing Band_gap_HSE")
            rec=make_record(row,"SNUMAT","TIER_3","HSE06","Band_gap_HSE",row["Band_gap_HSE"])
        else:
            raise ValueError(f"Unexpected SNUMAT tier: {tier}")
        if rec is not None:
            records.append(rec)
def process_halide(df,records):
    required=["tier","source_id","bandgap_value"]
    missing=[c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"JARVIS_HALIDE_PEROVSKITES missing columns: {missing}")
    for _,row in df.iterrows():
        tier=row["tier"]
        if tier=="TIER_1":
            method="PBE"
        elif tier=="TIER_3":
            method="HSE06"
        else:
            raise ValueError(f"Unexpected halide tier: {tier}")
        rec=make_record(row,"JARVIS_HALIDE_PEROVSKITES",tier,method,"bandgap_value",row["bandgap_value"])
        if rec is not None:
            records.append(rec)
print("="*100)
print("FIXING TIER NAMING + REBUILDING UNIFIED TIERED TEACHER MODELLING INDEX")
print("="*100)
normalize_tiers(SNUMAT_FILE,"SNUMAT")
normalize_tiers(HALIDE_FILE,"JARVIS_HALIDE_PEROVSKITES")
records=[]
for dataset,filename in FILES.items():
    print("\n"+"="*100)
    print(f"PROCESSING {dataset}")
    print("="*100)
    path=os.path.join(BASE,filename)
    df=pd.read_csv(path)
    print(f"Structures loaded: {len(df):,}")
    before=len(records)
    if dataset=="C2DB":
        add_standard_labels(df,dataset,[
            ("TIER_1","C2DB_DFT","c2db_dft_bandgap_eV"),
            ("TIER_3","C2DB_HSE","c2db_hse_bandgap_eV"),
            ("TIER_3","C2DB_GW","c2db_gw_bandgap_eV")
        ],records)
    elif dataset in ["JARVIS_2D","JARVIS_3D"]:
        add_standard_labels(df,dataset,[
            ("TIER_1","JARVIS_OPTB88","jarvis_optb88_bandgap_eV"),
            ("TIER_2","JARVIS_MBJ","jarvis_mbj_bandgap_eV"),
            ("TIER_3","JARVIS_HSE","jarvis_hse_bandgap_eV")
        ],records)
    elif dataset=="MATERIALS_PROJECT":
        add_standard_labels(df,dataset,[
            ("TIER_1","MP_DFT","mp_bandgap_eV")
        ],records)
    elif dataset=="SNUMAT":
        process_snumat(df,records)
    elif dataset=="JARVIS_HALIDE_PEROVSKITES":
        process_halide(df,records)
    print(f"Teacher label records added: {len(records)-before:,}")
out=pd.DataFrame(records)
key_cols=["source","source_id","tier","label_method","label_column"]
duplicates=out.duplicated(subset=key_cols,keep=False)
duplicate_count=int(duplicates.sum())
print("\n"+"="*100)
print("DUPLICATE TEACHER KEY CHECK")
print("="*100)
print(f"Duplicate teacher-key rows: {duplicate_count:,}")
if duplicate_count:
    print(out.loc[duplicates,key_cols+["bandgap_eV"]].head(50).to_string(index=False))
    raise ValueError("Duplicate teacher keys detected")
tier_counts=out["tier"].value_counts().sort_index()
dataset_counts=out["dataset"].value_counts().sort_index()
method_counts=out.groupby(["dataset","tier","label_method","label_column"]).size().reset_index(name="records")
audit_rows=[]
for dataset in FILES:
    subset=out[out["dataset"]==dataset]
    audit_rows.append({
        "dataset":dataset,
        "teacher_records":len(subset),
        "unique_structures":subset[["source","source_id"]].drop_duplicates().shape[0],
        "tier_1_records":int((subset["tier"]=="TIER_1").sum()),
        "tier_2_records":int((subset["tier"]=="TIER_2").sum()),
        "tier_3_records":int((subset["tier"]=="TIER_3").sum())
    })
audit=pd.DataFrame(audit_rows)
audit.to_csv(AUDIT,index=False)
out.to_csv(OUT,index=False)
print("\n"+"="*100)
print("FINAL SUMMARY")
print("="*100)
print(f"Total teacher records: {len(out):,}")
print(f"Tier 1: {(out['tier']=='TIER_1').sum():,}")
print(f"Tier 2: {(out['tier']=='TIER_2').sum():,}")
print(f"Tier 3: {(out['tier']=='TIER_3').sum():,}")
print(f"Unique structures: {out[['source','source_id']].drop_duplicates().shape[0]:,}")
print("\nDATASET × TIER × METHOD × LABEL COLUMN")
print(method_counts.to_string(index=False))
print("\nDATASET TOTALS")
print(dataset_counts.to_string())
print("\nWrote:")
print(OUT)
print(AUDIT)
print("="*100)
