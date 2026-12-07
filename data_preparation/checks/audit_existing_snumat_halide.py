import os,json,ast,math
import pandas as pd
import numpy as np
BASE=os.path.join(os.getcwd(),"STANDARDIZED_TEACHER_DATA")
FILES={
"SNUMAT":["clean_SNUMAT.csv","STANDARDIZED_SNUMAT.csv"],
"JARVIS_PEROVSKITE_HALIDE":["clean_JARVIS_halide_perovskites.csv","CLEAN_JARVIS_HALIDE_PEROVSKITE.csv","STANDARDIZED_JARVIS_PEROVSKITE_HALIDE.csv"]
}
ID_CANDIDATES=["source_id","material_id","id","jid","uid","unique_id","entry_id"]
FORMULA_CANDIDATES=["formula","formula_pretty","chemical_formula","reduced_formula"]
STRUCTURE_CANDIDATES=["structure","elements","atomic_numbers","positions","cell","lattice","pbc"]
NULL_STRINGS={"nan","none","null","na","n/a",""}
def find_file(candidates):
    for name in candidates:
        path=os.path.join(BASE,name)
        if os.path.exists(path):
            return path
    csvs=[f for f in os.listdir(BASE) if f.lower().endswith(".csv")]
    return None
def is_missing(x):
    if pd.isna(x):
        return True
    return isinstance(x,str) and x.strip().lower() in NULL_STRINGS
def parse_value(x):
    if isinstance(x,(list,dict)):
        return x
    if is_missing(x):
        return None
    s=str(x).strip()
    try:
        return json.loads(s)
    except:
        try:
            return ast.literal_eval(s)
        except:
            return None
def finite_number(x):
    try:
        return math.isfinite(float(x))
    except:
        return False
def detect_id(df):
    for c in ID_CANDIDATES:
        if c in df.columns:
            return c
    return None
def detect_formula(df):
    for c in FORMULA_CANDIDATES:
        if c in df.columns:
            return c
    return None
def numeric_audit(df):
    rows=[]
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            rows.append({"column":col,"dtype":str(df[col].dtype),"numeric_column":True,"non_null":int(df[col].notna().sum()),"non_numeric_contamination":0})
        elif df[col].dtype=="object":
            nonnull=df[col].dropna()
            if len(nonnull)==0:
                continue
            coerced=pd.to_numeric(nonnull,errors="coerce")
            numeric_fraction=float(coerced.notna().mean())
            if numeric_fraction>=0.95:
                rows.append({"column":col,"dtype":str(df[col].dtype),"numeric_column":False,"non_null":int(len(nonnull)),"non_numeric_contamination":int(coerced.isna().sum())})
    return rows
def structure_audit_row(row):
    errors=[]
    if "n_atoms" in row.index and not is_missing(row["n_atoms"]):
        try:
            if int(float(row["n_atoms"]))<=0:
                errors.append("invalid_n_atoms")
        except:
            errors.append("invalid_n_atoms")
    for col in ["elements","atomic_numbers","positions","cell","pbc","structure","lattice"]:
        if col in row.index and not is_missing(row[col]):
            if parse_value(row[col]) is None:
                errors.append(f"malformed_{col}")
    if "elements" in row.index and "atomic_numbers" in row.index:
        e=parse_value(row["elements"])
        z=parse_value(row["atomic_numbers"])
        if e is not None and z is not None and isinstance(e,list) and isinstance(z,list) and len(e)!=len(z):
            errors.append("elements_atomic_numbers_length_mismatch")
    if "positions" in row.index:
        p=parse_value(row["positions"])
        if p is not None and isinstance(p,list):
            for xyz in p:
                if not isinstance(xyz,(list,tuple)) or len(xyz)!=3 or not all(finite_number(v) for v in xyz):
                    errors.append("invalid_positions")
                    break
    if "cell" in row.index:
        c=parse_value(row["cell"])
        if c is not None:
            try:
                a=np.asarray(c,dtype=float)
                if a.shape!=(3,3) or not np.all(np.isfinite(a)):
                    errors.append("invalid_cell")
                elif abs(float(np.linalg.det(a)))<=1e-12:
                    errors.append("degenerate_cell")
            except:
                errors.append("invalid_cell")
    if "pbc" in row.index:
        p=parse_value(row["pbc"])
        if p is not None and (not isinstance(p,list) or len(p)!=3):
            errors.append("invalid_pbc")
    return errors
report=[]
schema_rows=[]
property_rows=[]
invalid_rows=[]
for dataset,candidates in FILES.items():
    path=find_file(candidates)
    if path is None:
        report.append(f"{dataset}\nFILE NOT FOUND\n")
        continue
    print("="*100)
    print(f"AUDITING {dataset}")
    print("="*100)
    print(f"File: {path}")
    df=pd.read_csv(path,low_memory=False)
    id_col=detect_id(df)
    formula_col=detect_formula(df)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")
    print(f"ID column: {id_col}")
    print(f"Formula column: {formula_col}")
    schema_rows.extend({"dataset":dataset,"column":c,"dtype":str(df[c].dtype),"null_count":int(df[c].isna().sum()),"null_percent":float(df[c].isna().mean()*100)} for c in df.columns)
    if id_col:
        id_clean=df[id_col].astype("string").str.strip()
        missing_id=int(id_clean.isna().sum()+id_clean.str.lower().isin(NULL_STRINGS).sum())
        duplicate_id=int(id_clean[id_clean.notna()].duplicated().sum())
    else:
        missing_id=len(df)
        duplicate_id=len(df)
    missing_formula=int(df[formula_col].isna().sum()) if formula_col else len(df)
    bad_string_rows=0
    for col in df.select_dtypes(include="object").columns:
        bad_string_rows+=int(df[col].astype("string").str.strip().str.lower().isin({"nan","none","null"}).sum())
    valid=0
    for i,(idx,row) in enumerate(df.iterrows(),1):
        errors=structure_audit_row(row)
        if errors:
            invalid_rows.append({"dataset":dataset,"row_index":idx,"source_id":row.get(id_col,np.nan) if id_col else np.nan,"reason":";".join(sorted(set(errors)))})
        else:
            valid+=1
        if i%10000==0 or i==len(df):
            print(f"Processed {i:,}/{len(df):,} | structurally_ok={valid:,} | invalid={i-valid:,}")
    for x in numeric_audit(df):
        x["dataset"]=dataset
        property_rows.append(x)
    report.append(f"{dataset}\nFile: {os.path.basename(path)}\nRows: {len(df):,}\nColumns: {len(df.columns):,}\nID column: {id_col}\nFormula column: {formula_col}\nMissing IDs: {missing_id:,}\nDuplicate IDs: {duplicate_id:,}\nMissing formulas: {missing_formula:,}\nLiteral null-like strings in object columns: {bad_string_rows:,}\nStructurally valid: {valid:,} ({valid/len(df)*100:.6f}%)\nStructurally invalid: {len(df)-valid:,} ({(len(df)-valid)/len(df)*100:.6f}%)\n")
    print(report[-1])
pd.DataFrame(schema_rows).to_csv(os.path.join(BASE,"SNUMAT_HALIDE_SCHEMA_AUDIT.csv"),index=False)
pd.DataFrame(property_rows).to_csv(os.path.join(BASE,"SNUMAT_HALIDE_NUMERIC_AUDIT.csv"),index=False)
pd.DataFrame(invalid_rows).to_csv(os.path.join(BASE,"SNUMAT_HALIDE_INVALID_ROWS.csv"),index=False)
with open(os.path.join(BASE,"SNUMAT_HALIDE_AUDIT_REPORT.txt"),"w") as f:
    f.write("="*100+"\nSNUMAT + JARVIS PEROVSKITE HALIDE ACCEPTANCE AUDIT\n"+"="*100+"\n\n"+"\n".join(report))
print("="*100)
print("AUDIT COMPLETE")
print("="*100)
print("Wrote:")
print("SNUMAT_HALIDE_AUDIT_REPORT.txt")
print("SNUMAT_HALIDE_SCHEMA_AUDIT.csv")
print("SNUMAT_HALIDE_NUMERIC_AUDIT.csv")
print("SNUMAT_HALIDE_INVALID_ROWS.csv")
