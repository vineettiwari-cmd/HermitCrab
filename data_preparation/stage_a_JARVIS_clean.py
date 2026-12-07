import os
import ast
import json
import numpy as np
import pandas as pd
BASE=os.path.expanduser("~/material_discovery_raw_structures")
RAW=os.path.join(BASE,"RAW_TEACHER_DATA")
OUT=os.path.join(BASE,"CLEAN_TEACHER_DATA")
os.makedirs(OUT,exist_ok=True)
def parse(x):
    if isinstance(x,(list,dict)):
        return x
    if pd.isna(x):
        return None
    s=str(x).strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        try:
            return ast.literal_eval(s)
        except Exception:
            return None
def finite_number(x):
    try:
        return np.isfinite(float(x))
    except Exception:
        return False
def clean_numeric_labels(df):
    protected={
        "source_id","formula","elements","atomic_numbers","positions","cell",
        "pbc","spacegroup_symbol","crystal_system","reference","source",
        "dimensionality"
    }
    for col in df.columns:
        if col in protected:
            continue
        before=df[col].isna().sum()
        coerced=pd.to_numeric(df[col],errors="coerce")
        if coerced.notna().sum()>0 or df[col].isna().all():
            df[col]=coerced
            after=df[col].isna().sum()
            print(f"{col}: before={before} after={after} newly_invalid={after-before}")
    return df
def validate_jarvis(row):
    errors=[]
    elements=parse(row.get("elements"))
    atomic_numbers=parse(row.get("atomic_numbers"))
    positions=parse(row.get("positions"))
    cell=parse(row.get("cell"))
    pbc=parse(row.get("pbc"))
    if not isinstance(elements,list) or len(elements)==0:
        errors.append("invalid_elements")
    if not isinstance(atomic_numbers,list) or len(atomic_numbers)==0:
        errors.append("invalid_atomic_numbers")
    if not isinstance(positions,list) or len(positions)==0:
        errors.append("invalid_positions")
    if not isinstance(cell,list) or len(cell)!=3:
        errors.append("invalid_cell")
    if not isinstance(pbc,list) or len(pbc)!=3:
        errors.append("invalid_pbc")
    if errors:
        return False,errors,None
    n=len(elements)
    if len(atomic_numbers)!=n:
        errors.append("species_length_mismatch")
    if len(positions)!=n:
        errors.append("position_length_mismatch")
    for z in atomic_numbers:
        try:
            zi=int(z)
            if zi<1 or zi>118:
                errors.append("invalid_atomic_number")
                break
        except Exception:
            errors.append("invalid_atomic_number")
            break
    for p in positions:
        if not isinstance(p,(list,tuple)) or len(p)!=3:
            errors.append("invalid_position_vector")
            break
        if not all(finite_number(v) for v in p):
            errors.append("nonfinite_position")
            break
    try:
        c=np.asarray(cell,dtype=float)
        if c.shape!=(3,3):
            errors.append("invalid_cell_shape")
        elif not np.all(np.isfinite(c)):
            errors.append("nonfinite_cell")
        elif abs(np.linalg.det(c))<1e-10:
            errors.append("degenerate_cell")
    except Exception:
        errors.append("invalid_cell_values")
    return len(errors)==0,errors,n
def clean_jarvis(dataset,raw_file,clean_file,audit_file):
    print("="*100)
    print(f"CLEANING {dataset}")
    print("="*100)
    raw_path=os.path.join(RAW,raw_file)
    clean_path=os.path.join(OUT,clean_file)
    audit_path=os.path.join(OUT,audit_file)
    df=pd.read_csv(raw_path,low_memory=False)
    print(f"Rows loaded: {len(df):,}")
    print(f"\nNUMERIC COERCION: {dataset}")
    df=clean_numeric_labels(df)
    seen=set()
    clean_rows=[]
    audit=[]
    repaired_natoms=0
    for i,(_,row) in enumerate(df.iterrows(),1):
        if i%5000==0 or i==len(df):
            print(f"Processed {i:,}/{len(df):,} | Kept {len(clean_rows):,}")
        reasons=[]
        sid=row.get("source_id")
        if pd.isna(sid) or not str(sid).strip():
            reasons.append("missing_id")
            sid_clean=None
        else:
            sid_clean=str(sid).strip()
        actual_n=None
        if not reasons:
            valid,errs,actual_n=validate_jarvis(row)
            if not valid:
                reasons.extend(errs)
        if not reasons and sid_clean in seen:
            reasons.append("duplicate_id")
        if not reasons:
            seen.add(sid_clean)
            r=row.copy()
            r["source_id"]=sid_clean
            if "n_atoms" in r.index and actual_n is not None:
                old_n=r["n_atoms"]
                try:
                    if int(old_n)!=actual_n:
                        repaired_natoms+=1
                        reasons_for_audit="repaired_n_atoms"
                    else:
                        reasons_for_audit=""
                except Exception:
                    repaired_natoms+=1
                    reasons_for_audit="repaired_n_atoms"
                r["n_atoms"]=actual_n
            else:
                reasons_for_audit=""
            r["source"]=dataset
            clean_rows.append(r)
            audit.append({"row_index":i-1,"source_id":sid_clean,"status":"KEPT","reason":reasons_for_audit})
        else:
            audit.append({"row_index":i-1,"source_id":sid_clean,"status":"REMOVED","reason":";".join(reasons)})
    clean_df=pd.DataFrame(clean_rows)
    audit_df=pd.DataFrame(audit)
    clean_df.to_csv(clean_path,index=False)
    audit_df.to_csv(audit_path,index=False)
    removed=(audit_df["status"]=="REMOVED").sum()
    kept=(audit_df["status"]=="KEPT").sum()
    print("\nRESULT")
    print(f"Original rows: {len(df):,}")
    print(f"Kept rows: {kept:,}")
    print(f"Removed rows: {removed:,}")
    print(f"Repaired n_atoms metadata: {repaired_natoms:,}")
    if removed:
        print("\nREMOVAL REASONS")
        print(audit_df.loc[audit_df["status"]=="REMOVED","reason"].value_counts().to_string())
    print(f"\nWrote: {clean_path}")
    print(f"Wrote: {audit_path}")
    return len(df),kept,removed,repaired_natoms
print("="*100)
print("JARVIS STRUCTURE-ONLY RECLEANING")
print("="*100)
r2=clean_jarvis("JARVIS_2D","RAW_JARVIS_2D_STRUCTURES.csv","CLEAN_JARVIS_2D.csv","AUDIT_CLEAN_JARVIS_2D.csv")
r3=clean_jarvis("JARVIS_3D","RAW_JARVIS_3D_STRUCTURES.csv","CLEAN_JARVIS_3D.csv","AUDIT_CLEAN_JARVIS_3D.csv")
print("\n"+"="*100)
print("JARVIS RECLEANING COMPLETE")
print("="*100)
print(f"JARVIS_2D: original={r2[0]:,} kept={r2[1]:,} removed={r2[2]:,} repaired_n_atoms={r2[3]:,}")
print(f"JARVIS_3D: original={r3[0]:,} kept={r3[1]:,} removed={r3[2]:,} repaired_n_atoms={r3[3]:,}")
