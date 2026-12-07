import os,json,ast,math
import pandas as pd
import numpy as np
BASE=str(__import__('pathlib').Path(__file__).resolve().parents[0]) + "/"
RAW=os.path.join(BASE,"RAW_TEACHER_DATA")
OUT=os.path.join(BASE,"CLEAN_TEACHER_DATA")
os.makedirs(OUT,exist_ok=True)
DATASETS={
"C2DB":("RAW_C2DB.csv","CLEAN_C2DB.csv","AUDIT_C2DB.csv","unique_id"),
"JARVIS_2D":("RAW_JARVIS_2D_STRUCTURES.csv","CLEAN_JARVIS_2D.csv","AUDIT_JARVIS_2D.csv","source_id"),
"JARVIS_3D":("RAW_JARVIS_3D_STRUCTURES.csv","CLEAN_JARVIS_3D.csv","AUDIT_JARVIS_3D.csv","source_id"),
"MATERIALS_PROJECT":("RAW_MATERIALS_PROJECT.csv","CLEAN_MATERIALS_PROJECT.csv","AUDIT_MATERIALS_PROJECT.csv","material_id")
}
def missing(x):
    return pd.isna(x) or (isinstance(x,str) and not x.strip())
def parse(x):
    if isinstance(x,(list,dict)):
        return x
    if missing(x):
        return None
    try:
        return json.loads(x)
    except:
        try:
            return ast.literal_eval(x)
        except:
            return None
def finite(x):
    try:
        return np.isfinite(float(x))
    except:
        return False
def validate_array(a,n=None,width=None):
    if not isinstance(a,list):
        return False
    if n is not None and len(a)!=n:
        return False
    for row in a:
        if width is not None:
            if not isinstance(row,(list,tuple)) or len(row)!=width:
                return False
            if not all(finite(v) for v in row):
                return False
        elif not finite(row):
            return False
    return True
def validate_standard(row,schema):
    errors=[]
    elements=parse(row[schema["elements"]])
    numbers=parse(row[schema["numbers"]])
    positions=parse(row[schema["positions"]])
    cell=parse(row[schema["cell"]])
    n=row[schema["natoms"]]
    try:
        n=int(n)
        if n<=0:
            errors.append("invalid_natoms")
    except:
        errors.append("invalid_natoms")
        return False,errors
    if not isinstance(elements,list) or len(elements)!=n or any(not isinstance(x,str) or not x.strip() for x in elements):
        errors.append("invalid_elements")
    if not validate_array(numbers,n):
        errors.append("invalid_atomic_numbers")
    else:
        try:
            if any(int(x)<=0 or int(x)>118 for x in numbers):
                errors.append("invalid_atomic_numbers")
        except:
            errors.append("invalid_atomic_numbers")
    if not validate_array(positions,n,3):
        errors.append("invalid_positions")
    if not validate_array(cell,3,3):
        errors.append("invalid_cell")
    else:
        try:
            det=float(np.linalg.det(np.array(cell,dtype=float)))
            if not np.isfinite(det) or abs(det)<=1e-10:
                errors.append("degenerate_cell")
        except:
            errors.append("invalid_cell")
    return len(errors)==0,errors
def validate_mp_structure(row):
    errors=[]
    structure=parse(row["structure"])
    if not isinstance(structure,dict):
        return False,["invalid_structure_json"]
    lattice=structure.get("lattice",{})
    matrix=lattice.get("matrix")
    sites=structure.get("sites")
    n=row["nsites"]
    try:
        n=int(n)
        if n<=0:
            errors.append("invalid_nsites")
    except:
        errors.append("invalid_nsites")
        return False,errors
    if not validate_array(matrix,3,3):
        errors.append("invalid_cell")
    else:
        try:
            det=float(np.linalg.det(np.array(matrix,dtype=float)))
            if not np.isfinite(det) or abs(det)<=1e-10:
                errors.append("degenerate_cell")
        except:
            errors.append("invalid_cell")
    if not isinstance(sites,list) or len(sites)!=n:
        errors.append("invalid_sites")
    else:
        for site in sites:
            if not isinstance(site,dict):
                errors.append("invalid_sites")
                break
            xyz=site.get("xyz")
            abc=site.get("abc")
            species=site.get("species")
            if not validate_array(xyz,3):
                errors.append("invalid_positions")
                break
            if not validate_array(abc,3):
                errors.append("invalid_fractional_positions")
                break
            if not isinstance(species,list) or len(species)==0:
                errors.append("invalid_species")
                break
            valid_species=False
            for sp in species:
                if isinstance(sp,dict) and isinstance(sp.get("element"),str) and sp.get("element").strip():
                    valid_species=True
                    break
            if not valid_species:
                errors.append("invalid_species")
                break
    return len(errors)==0,errors
def clean_numeric_labels(df,protected):
    print("\nNUMERIC COERCION")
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
def clean_dataset(name,raw_file,clean_file,audit_file,id_col):
    path=os.path.join(RAW,raw_file)
    print("\n"+"="*100)
    print(f"CLEANING {name}")
    print("="*100)
    df=pd.read_csv(path,low_memory=False)
    print(f"Rows loaded: {len(df):,}")
    protected={
        id_col,"source_id","material_id","unique_id","db_id","formula","formula_pretty",
        "elements","chemical_symbols","atomic_numbers","positions","cell","pbc",
        "structure","symmetry","reference","source","spacegroup_symbol",
        "crystal_system","dimensionality","spacegroup_number","spg_number",
        "spg_symbol","international","label","layergroup","bravais_search",
        "bravais_type","folder","olduid","uid","source_uid","raw_key_value_pairs",
        "dyn_stab","spin_axis","spin_axis_u","calculation_variant"
    }
    df=clean_numeric_labels(df,protected)
    if name=="C2DB":
        schema={"elements":"chemical_symbols","numbers":"atomic_numbers","positions":"positions","cell":"cell","natoms":"natoms"}
    elif name.startswith("JARVIS"):
        schema={"elements":"elements","numbers":"atomic_numbers","positions":"positions","cell":"cell","natoms":"n_atoms"}
    else:
        schema=None
    seen_ids=set()
    clean_rows=[]
    audit_rows=[]
    total=len(df)
    for i,(_,row) in enumerate(df.iterrows(),1):
        reasons=[]
        source_id_clean=None
        source_id=row.get(id_col)
        if missing(source_id):
            reasons.append("missing_id")
        else:
            source_id_clean=str(source_id).strip()
            if not source_id_clean:
                reasons.append("empty_id")
        if not reasons:
            if name=="MATERIALS_PROJECT":
                valid,errs=validate_mp_structure(row)
            else:
                valid,errs=validate_standard(row,schema)
            if not valid:
                reasons.extend(errs)
        if not reasons:
            if source_id_clean in seen_ids:
                reasons.append("duplicate_id")
            else:
                seen_ids.add(source_id_clean)
        status="REMOVED" if reasons else "KEPT"
        audit_rows.append({"row_number":i-1,"dataset":name,"source_id":source_id_clean,"status":status,"reasons":";".join(reasons)})
        if not reasons:
            new_row=row.copy()
            new_row["source_id"]=source_id_clean
            new_row["source"]=name
            clean_rows.append(new_row)
        if i==1 or i%5000==0 or i==total:
            print(f"Processed {i:,}/{total:,} | Kept {len(clean_rows):,} | Removed {i-len(clean_rows):,}")
    clean_df=pd.DataFrame(clean_rows)
    audit_df=pd.DataFrame(audit_rows)
    clean_path=os.path.join(OUT,clean_file)
    audit_path=os.path.join(OUT,audit_file)
    clean_df.to_csv(clean_path,index=False)
    audit_df.to_csv(audit_path,index=False)
    removed=audit_df[audit_df["status"]=="REMOVED"]
    print("\nRESULT")
    print(f"Input rows: {len(df):,}")
    print(f"Kept rows: {len(clean_df):,}")
    print(f"Removed rows: {len(removed):,}")
    if len(removed):
        print("\nREMOVAL REASONS")
        reasons=removed["reasons"].str.split(";").explode().value_counts()
        for reason,count in reasons.items():
            print(f"{reason}: {count:,}")
    print(f"\nClean file: {clean_path}")
    print(f"Audit file: {audit_path}")
    return {"input":len(df),"kept":len(clean_df),"removed":len(removed)}
print("="*100)
print("STAGE A — RAW TEACHER DATA CLEANING")
print("="*100)
results={}
for name,(raw_file,clean_file,audit_file,id_col) in DATASETS.items():
    results[name]=clean_dataset(name,raw_file,clean_file,audit_file,id_col)
print("\n"+"="*100)
print("STAGE A COMPLETE")
print("="*100)
for name,result in results.items():
    print(f"{name}: input={result['input']:,} kept={result['kept']:,} removed={result['removed']:,}")
