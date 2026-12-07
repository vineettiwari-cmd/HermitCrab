import os
import json
import ast
import math
import hashlib
import pandas as pd
import numpy as np
BASE=os.path.expanduser("~/material_discovery_raw_structures/STANDARDIZED_TEACHER_DATA")
FILES={"SNUMAT":"clean_SNUMAT.csv","JARVIS_PEROVSKITE_HALIDE":"clean_JARVIS_halide_perovskites.csv"}
OUT=BASE
NULL_STRINGS={"","nan","none","null","na","n/a","<br>","nat","missing","unknown"}
STRUCTURE_COLS=["formula","n_atoms","elements","atomic_numbers","positions","cell","pbc"]
def parse_value(x):
    if pd.isna(x):
        return None
    if isinstance(x,(list,dict)):
        return x
    if isinstance(x,str):
        s=x.strip()
        if s.lower() in NULL_STRINGS:
            return None
        try:
            return json.loads(s)
        except Exception:
            try:
                return ast.literal_eval(s)
            except Exception:
                return None
    return None
def canonical(x):
    if x is None:
        return None
    if isinstance(x,np.ndarray):
        x=x.tolist()
    try:
        return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False)
    except Exception:
        return str(x)
def fingerprint(row,cols):
    values={}
    for c in cols:
        if c not in row.index:
            values[c]=None
        elif c in ["elements","atomic_numbers","positions","cell","pbc"]:
            values[c]=canonical(parse_value(row[c]))
        else:
            v=row[c]
            values[c]=None if pd.isna(v) else str(v).strip()
    payload=json.dumps(values,sort_keys=True,separators=(",",":"))
    return hashlib.sha256(payload.encode()).hexdigest()
def is_finite_number(x):
    try:
        return np.isfinite(float(x))
    except Exception:
        return False
def validate_structure(row):
    errors=[]
    formula=row.get("formula")
    if pd.isna(formula) or not str(formula).strip():
        errors.append("missing_formula")
    try:
        n=int(float(row.get("n_atoms")))
        if n<=0:
            errors.append("invalid_n_atoms")
    except Exception:
        n=None
        errors.append("invalid_n_atoms")
    elements=parse_value(row.get("elements"))
    numbers=parse_value(row.get("atomic_numbers"))
    positions=parse_value(row.get("positions"))
    cell=parse_value(row.get("cell"))
    pbc=parse_value(row.get("pbc"))
    if not isinstance(elements,list):
        errors.append("malformed_elements")
    elif n is not None and len(elements)!=n:
        errors.append("elements_length_mismatch")
    if not isinstance(numbers,list):
        errors.append("malformed_atomic_numbers")
    elif n is not None and len(numbers)!=n:
        errors.append("atomic_numbers_length_mismatch")
    if not isinstance(positions,list):
        errors.append("malformed_positions")
    elif n is not None and len(positions)!=n:
        errors.append("positions_length_mismatch")
    else:
        for p in positions:
            if not isinstance(p,(list,tuple)) or len(p)!=3:
                errors.append("invalid_position_shape")
                break
            if not all(is_finite_number(v) for v in p):
                errors.append("nonfinite_position")
                break
    if not isinstance(cell,list) or len(cell)!=3 or not all(isinstance(v,(list,tuple)) and len(v)==3 for v in cell):
        errors.append("invalid_cell_shape")
    else:
        try:
            arr=np.asarray(cell,dtype=float)
            if not np.isfinite(arr).all():
                errors.append("nonfinite_cell")
            elif abs(np.linalg.det(arr))<=1e-12:
                errors.append("degenerate_cell")
        except Exception:
            errors.append("invalid_cell_values")
    if not isinstance(pbc,list) or len(pbc)!=3:
        errors.append("invalid_pbc")
    else:
        valid_bool={True,False,0,1}
        if not all(v in valid_bool for v in pbc):
            errors.append("invalid_pbc_values")
    if isinstance(elements,list) and isinstance(numbers,list) and len(elements)==len(numbers):
        try:
            from ase.data import atomic_numbers as ase_numbers
            for e,z in zip(elements,numbers):
                if str(e) not in ase_numbers or int(z)!=ase_numbers[str(e)]:
                    errors.append("element_atomic_number_mismatch")
                    break
        except Exception:
            pass
    return errors
def detect_id_column(df):
    for c in ["source_id","material_id","id","jid","uid","unique_id"]:
        if c in df.columns:
            return c
    raise ValueError("No recognized identifier column found")
def classify_column(df,col):
    s=df[col]
    nonnull=s.dropna()
    if len(nonnull)==0:
        return "all_missing"
    numeric=pd.to_numeric(nonnull,errors="coerce")
    if len(nonnull)>0 and numeric.notna().mean()>=0.95:
        return "numeric"
    return "metadata"
def audit_dataset(name,path):
    print("="*100)
    print(f"AUDITING {name}")
    print("="*100)
    df=pd.read_csv(path,low_memory=False)
    id_col=detect_id_column(df)
    if "source_id" not in df.columns:
        df["source_id"]=df[id_col].astype(str).str.strip()
    else:
        df["source_id"]=df["source_id"].astype(str).str.strip()
    if "source" not in df.columns:
        df["source"]=name
    print(f"File: {path}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"ID column used: {id_col}")
    schema_rows=[]
    numeric_rows=[]
    null_rows=[]
    for c in df.columns:
        dtype=str(df[c].dtype)
        missing=int(df[c].isna().sum())
        kind=classify_column(df,c)
        schema_rows.append({"dataset":name,"column":c,"dtype":dtype,"classification":kind,"rows":len(df),"non_null":len(df)-missing,"missing":missing,"missing_percent":100*missing/len(df) if len(df) else 0,"unique_non_null":int(df[c].nunique(dropna=True))})
        if df[c].dtype==object or str(df[c].dtype).startswith("string"):
            mask=df[c].astype(str).str.strip().str.lower().isin(NULL_STRINGS)
            count=int(mask.sum())
            if count:
                for value,count_value in df.loc[mask,c].astype(str).value_counts().items():
                    null_rows.append({"dataset":name,"column":c,"literal_value":value,"count":int(count_value)})
        if kind=="numeric":
            before=int(df[c].isna().sum())
            coerced=pd.to_numeric(df[c],errors="coerce")
            after=int(coerced.isna().sum())
            nonfinite=int(np.isinf(coerced.dropna()).sum())
            numeric_rows.append({"dataset":name,"column":c,"missing_before":before,"missing_after_coercion":after,"newly_invalid":after-before,"nonfinite":nonfinite,"numeric_non_null":int(coerced.notna().sum())})
    duplicate_mask=df["source_id"].duplicated(keep=False)
    duplicate_df=df.loc[duplicate_mask].copy()
    group_sizes=df.groupby("source_id",dropna=False).size()
    duplicate_groups=group_sizes[group_sizes>1]
    exact_duplicate_rows=int(df.duplicated().sum())
    structure_audit=[]
    invalid_rows=[]
    total=len(df)
    for i,(idx,row) in enumerate(df.iterrows(),1):
        errors=validate_structure(row)
        ok=len(errors)==0
        structure_audit.append({"dataset":name,"row_index":idx,"source_id":row["source_id"],"structurally_valid":ok,"errors":";".join(errors)})
        if not ok:
            invalid_rows.append({"dataset":name,"row_index":idx,"source_id":row["source_id"],"formula":row.get("formula"),"errors":";".join(errors)})
        if i%10000==0 or i==total:
            print(f"Processed structure audit {i:,}/{total:,} | valid={i-len(invalid_rows):,} | invalid={len(invalid_rows):,}")
    structural_fp_cols=[c for c in STRUCTURE_COLS if c in df.columns]
    duplicate_group_rows=[]
    pair_rows=[]
    for source_id,group in duplicate_df.groupby("source_id",sort=False):
        fps=group.apply(lambda r:fingerprint(r,structural_fp_cols),axis=1)
        unique_structures=int(fps.nunique())
        if unique_structures==1:
            structure_status="SAME_STRUCTURE"
        else:
            structure_status="DIFFERENT_STRUCTURE"
        rows=group.to_dict("records")
        differing_cols=set()
        for c in df.columns:
            vals=[]
            for _,r in group.iterrows():
                v=r[c]
                if c in ["elements","atomic_numbers","positions","cell","pbc"]:
                    vals.append(canonical(parse_value(v)))
                else:
                    vals.append(None if pd.isna(v) else str(v))
            if len(set(vals))>1:
                differing_cols.add(c)
        exact_row_duplicate=len(group.drop_duplicates())<len(group)
        duplicate_group_rows.append({"dataset":name,"source_id":source_id,"group_size":len(group),"unique_structures":unique_structures,"structure_status":structure_status,"exact_duplicate_rows_within_group":exact_row_duplicate,"differing_columns":";".join(sorted(differing_cols))})
        if len(group)==2:
            a=group.iloc[0]
            b=group.iloc[1]
            for c in df.columns:
                va=canonical(parse_value(a[c])) if c in ["elements","atomic_numbers","positions","cell","pbc"] else (None if pd.isna(a[c]) else str(a[c]))
                vb=canonical(parse_value(b[c])) if c in ["elements","atomic_numbers","positions","cell","pbc"] else (None if pd.isna(b[c]) else str(b[c]))
                pair_rows.append({"dataset":name,"source_id":source_id,"column":c,"value_1":va,"value_2":vb,"same":va==vb})
    fidelity_keywords=["tier","fidelity","level","method","dft","hse","gw","pbe","bandgap","band_gap","gap","target","property"]
    fidelity_cols=[c for c in df.columns if any(k in c.lower() for k in fidelity_keywords)]
    metadata_cols=[c for c in df.columns if c not in structural_fp_cols and c not in ["source","source_id"]]
    valid_count=total-len(invalid_rows)
    summary={
        "dataset":name,
        "rows":total,
        "columns":len(df.columns),
        "id_column":id_col,
        "missing_ids":int(df["source_id"].isna().sum()),
        "unique_ids":int(df["source_id"].nunique()),
        "duplicate_id_rows":int(duplicate_mask.sum()),
        "duplicate_id_groups":int(len(duplicate_groups)),
        "maximum_group_size":int(group_sizes.max()),
        "exact_duplicate_rows":exact_duplicate_rows,
        "structurally_valid":valid_count,
        "structurally_invalid":len(invalid_rows),
        "structurally_valid_percent":100*valid_count/total if total else 0,
        "fidelity_related_columns":";".join(fidelity_cols),
        "metadata_columns":";".join(metadata_cols)
    }
    return summary,schema_rows,numeric_rows,null_rows,structure_audit,invalid_rows,duplicate_group_rows,pair_rows
all_summary=[]
all_schema=[]
all_numeric=[]
all_null=[]
all_structure=[]
all_invalid=[]
all_groups=[]
all_pairs=[]
for name,file_name in FILES.items():
    path=os.path.join(BASE,file_name)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    result=audit_dataset(name,path)
    all_summary.append(result[0])
    all_schema.extend(result[1])
    all_numeric.extend(result[2])
    all_null.extend(result[3])
    all_structure.extend(result[4])
    all_invalid.extend(result[5])
    all_groups.extend(result[6])
    all_pairs.extend(result[7])
pd.DataFrame(all_summary).to_csv(os.path.join(OUT,"SNUMAT_HALIDE_FIDELITY_SUMMARY.csv"),index=False)
pd.DataFrame(all_schema).to_csv(os.path.join(OUT,"SNUMAT_HALIDE_SCHEMA_AUDIT.csv"),index=False)
pd.DataFrame(all_numeric).to_csv(os.path.join(OUT,"SNUMAT_HALIDE_NUMERIC_AUDIT.csv"),index=False)
pd.DataFrame(all_null).to_csv(os.path.join(OUT,"SNUMAT_HALIDE_NULL_LIKE_AUDIT.csv"),index=False)
pd.DataFrame(all_structure).to_csv(os.path.join(OUT,"SNUMAT_HALIDE_STRUCTURE_AUDIT.csv"),index=False)
pd.DataFrame(all_invalid).to_csv(os.path.join(OUT,"SNUMAT_HALIDE_INVALID_ROWS.csv"),index=False)
pd.DataFrame(all_groups).to_csv(os.path.join(OUT,"SNUMAT_HALIDE_DUPLICATE_GROUP_AUDIT.csv"),index=False)
pd.DataFrame(all_pairs).to_csv(os.path.join(OUT,"SNUMAT_HALIDE_DUPLICATE_PAIR_AUDIT.csv"),index=False)
report=[]
report.append("="*100)
report.append("SNUMAT + JARVIS HALIDE FIDELITY AND DUPLICATE-ID AUDIT")
report.append("="*100)
for s in all_summary:
    report.append("")
    report.append(s["dataset"])
    report.append("-"*100)
    for k,v in s.items():
        if k!="dataset":
            report.append(f"{k}: {v}")
    groups=[g for g in all_groups if g["dataset"]==s["dataset"]]
    same=sum(g["structure_status"]=="SAME_STRUCTURE" for g in groups)
    different=sum(g["structure_status"]=="DIFFERENT_STRUCTURE" for g in groups)
    report.append(f"duplicate groups with same structure: {same}")
    report.append(f"duplicate groups with different structure: {different}")
    report.append(f"literal null-like entries: {sum(x['count'] for x in all_null if x['dataset']==s['dataset'])}")
report.append("")
report.append("="*100)
report.append("INTERPRETATION RULE")
report.append("="*100)
report.append("Duplicate source_id values are expected when the same material is represented at multiple calculation fidelities.")
report.append("A duplicate group is acceptable only when its structural representation is consistent or when structural differences are explicitly explained by the dataset semantics.")
report.append("The DUPLICATE_GROUP_AUDIT identifies structural consistency for every repeated material ID.")
report.append("The DUPLICATE_PAIR_AUDIT identifies exactly which fields differ between two-record groups, allowing Tier 1 versus Tier 3 differences to be inspected directly.")
with open(os.path.join(OUT,"SNUMAT_HALIDE_FIDELITY_AUDIT_REPORT.txt"),"w") as f:
    f.write("\n".join(report))
print("="*100)
print("AUDIT COMPLETE")
print("="*100)
for s in all_summary:
    print(f"{s['dataset']}: rows={s['rows']:,} duplicate_groups={s['duplicate_id_groups']:,} structurally_valid={s['structurally_valid']:,} invalid={s['structurally_invalid']:,}")
print("Wrote:")
print("SNUMAT_HALIDE_FIDELITY_AUDIT_REPORT.txt")
print("SNUMAT_HALIDE_FIDELITY_SUMMARY.csv")
print("SNUMAT_HALIDE_SCHEMA_AUDIT.csv")
print("SNUMAT_HALIDE_NUMERIC_AUDIT.csv")
print("SNUMAT_HALIDE_NULL_LIKE_AUDIT.csv")
print("SNUMAT_HALIDE_STRUCTURE_AUDIT.csv")
print("SNUMAT_HALIDE_INVALID_ROWS.csv")
print("SNUMAT_HALIDE_DUPLICATE_GROUP_AUDIT.csv")
print("SNUMAT_HALIDE_DUPLICATE_PAIR_AUDIT.csv")
