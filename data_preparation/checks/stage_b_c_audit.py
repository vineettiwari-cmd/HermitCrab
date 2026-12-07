import os
import json
import ast
import math
import numpy as np
import pandas as pd

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
OUT_DIR=os.path.join(BASE_DIR,"STANDARDIZED_TEACHER_DATA")
FILES={
    "C2DB":"STANDARDIZED_C2DB.csv",
    "JARVIS_2D":"STANDARDIZED_JARVIS_2D.csv",
    "JARVIS_3D":"STANDARDIZED_JARVIS_3D.csv",
    "MATERIALS_PROJECT":"STANDARDIZED_MATERIALS_PROJECT.csv"
}
REQUIRED_COLUMNS=["source","source_id","formula","n_atoms","elements","atomic_numbers","positions","cell","pbc"]
PROPERTY_COLUMNS={
    "C2DB":[
        "c2db_dft_bandgap_eV","c2db_hse_bandgap_eV","c2db_gw_bandgap_eV",
        "c2db_dft_direct_bandgap_eV","c2db_hse_direct_bandgap_eV","c2db_gw_direct_bandgap_eV",
        "c2db_dft_direct_bandgap_nosoc_eV","c2db_formation_energy_eV",
        "c2db_energy_above_hull_eV","c2db_total_energy_eV","c2db_thickness_A",
        "c2db_dft_cbm_eV","c2db_hse_cbm_eV","c2db_gw_cbm_eV",
        "c2db_dft_vbm_eV","c2db_hse_vbm_eV","c2db_gw_vbm_eV"
    ],
    "JARVIS_2D":[
        "jarvis_optb88_bandgap_eV","jarvis_mbj_bandgap_eV","jarvis_hse_bandgap_eV",
        "jarvis_formation_energy_per_atom_eV","jarvis_energy_above_hull_eV",
        "jarvis_optb88_total_energy_eV","jarvis_magmom","jarvis_bulk_modulus_kv_GPa",
        "jarvis_shear_modulus_gv_GPa","jarvis_avg_electron_mass",
        "jarvis_avg_hole_mass","jarvis_exfoliation_energy"
    ],
    "JARVIS_3D":[
        "jarvis_optb88_bandgap_eV","jarvis_mbj_bandgap_eV","jarvis_hse_bandgap_eV",
        "jarvis_formation_energy_per_atom_eV","jarvis_energy_above_hull_eV",
        "jarvis_optb88_total_energy_eV","jarvis_magmom","jarvis_bulk_modulus_kv_GPa",
        "jarvis_shear_modulus_gv_GPa","jarvis_avg_electron_mass",
        "jarvis_avg_hole_mass","jarvis_exfoliation_energy"
    ],
    "MATERIALS_PROJECT":[
        "mp_bandgap_eV","mp_formation_energy_per_atom_eV",
        "mp_energy_above_hull_eV","mp_density","mp_volume"
    ]
}
ATOMIC_NUMBERS={
    "H":1,"He":2,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Ne":10,
    "Na":11,"Mg":12,"Al":13,"Si":14,"P":15,"S":16,"Cl":17,"Ar":18,
    "K":19,"Ca":20,"Sc":21,"Ti":22,"V":23,"Cr":24,"Mn":25,"Fe":26,
    "Co":27,"Ni":28,"Cu":29,"Zn":30,"Ga":31,"Ge":32,"As":33,"Se":34,
    "Br":35,"Kr":36,"Rb":37,"Sr":38,"Y":39,"Zr":40,"Nb":41,"Mo":42,
    "Tc":43,"Ru":44,"Rh":45,"Pd":46,"Ag":47,"Cd":48,"In":49,"Sn":50,
    "Sb":51,"Te":52,"I":53,"Xe":54,"Cs":55,"Ba":56,"La":57,"Ce":58,
    "Pr":59,"Nd":60,"Pm":61,"Sm":62,"Eu":63,"Gd":64,"Tb":65,"Dy":66,
    "Ho":67,"Er":68,"Tm":69,"Yb":70,"Lu":71,"Hf":72,"Ta":73,"W":74,
    "Re":75,"Os":76,"Ir":77,"Pt":78,"Au":79,"Hg":80,"Tl":81,"Pb":82,
    "Bi":83,"Po":84,"At":85,"Rn":86,"Fr":87,"Ra":88,"Ac":89,"Th":90,
    "Pa":91,"U":92,"Np":93,"Pu":94,"Am":95,"Cm":96,"Bk":97,"Cf":98,
    "Es":99,"Fm":100,"Md":101,"No":102,"Lr":103,"Rf":104,"Db":105,
    "Sg":106,"Bh":107,"Hs":108,"Mt":109,"Ds":110,"Rg":111,"Cn":112,
    "Nh":113,"Fl":114,"Mc":115,"Lv":116,"Ts":117,"Og":118
}

def is_missing(x):
    if x is None:
        return True
    if isinstance(x,float) and math.isnan(x):
        return True
    if isinstance(x,str) and x.strip().lower() in {"","nan","none","null","<br>"}:
        return True
    return False

def parse_value(x):
    if isinstance(x,(list,tuple,dict)):
        return x
    if is_missing(x):
        raise ValueError("missing")
    if not isinstance(x,str):
        raise ValueError("unsupported_type")
    s=x.strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return ast.literal_eval(s)
    except Exception:
        raise ValueError("malformed_json")

def is_bool(x):
    return isinstance(x,(bool,np.bool_))

def is_finite_number(x):
    try:
        return math.isfinite(float(x))
    except Exception:
        return False

def has_label(row,col):
    if col not in row.index:
        return False
    x=row[col]
    if is_missing(x):
        return False
    try:
        return math.isfinite(float(x))
    except Exception:
        return False

def validate_structure(row):
    reasons=[]
    parsed={}
    for col in ["elements","atomic_numbers","positions","cell","pbc"]:
        try:
            parsed[col]=parse_value(row[col])
        except ValueError as e:
            reasons.append(f"{col}_{str(e)}")
    if reasons:
        return False,reasons
    try:
        n_atoms=int(float(row["n_atoms"]))
        if n_atoms<=0:
            reasons.append("invalid_n_atoms")
    except Exception:
        n_atoms=None
        reasons.append("invalid_n_atoms")
    elements=parsed["elements"]
    atomic_numbers=parsed["atomic_numbers"]
    positions=parsed["positions"]
    cell=parsed["cell"]
    pbc=parsed["pbc"]
    if not isinstance(elements,list):
        reasons.append("elements_not_list")
    if not isinstance(atomic_numbers,list):
        reasons.append("atomic_numbers_not_list")
    if not isinstance(positions,list):
        reasons.append("positions_not_list")
    if n_atoms is not None:
        if isinstance(elements,list) and len(elements)!=n_atoms:
            reasons.append("elements_length_mismatch")
        if isinstance(atomic_numbers,list) and len(atomic_numbers)!=n_atoms:
            reasons.append("atomic_numbers_length_mismatch")
        if isinstance(positions,list) and len(positions)!=n_atoms:
            reasons.append("positions_length_mismatch")
    if isinstance(positions,list):
        for pos in positions:
            if not isinstance(pos,(list,tuple)) or len(pos)!=3:
                reasons.append("invalid_position_dimension")
                break
            if not all(is_finite_number(v) for v in pos):
                reasons.append("nonfinite_position")
                break
    if not isinstance(cell,(list,tuple)) or len(cell)!=3:
        reasons.append("invalid_cell_shape")
    else:
        valid_rows=True
        for vec in cell:
            if not isinstance(vec,(list,tuple)) or len(vec)!=3:
                valid_rows=False
                break
            if not all(is_finite_number(v) for v in vec):
                valid_rows=False
                reasons.append("nonfinite_cell")
                break
        if not valid_rows and "nonfinite_cell" not in reasons:
            reasons.append("invalid_cell_shape")
        if valid_rows:
            try:
                det=float(np.linalg.det(np.array(cell,dtype=float)))
                if not math.isfinite(det):
                    reasons.append("nonfinite_cell_determinant")
                elif abs(det)<=1e-10:
                    reasons.append("degenerate_cell")
            except Exception:
                reasons.append("invalid_cell_determinant")
    if not isinstance(pbc,(list,tuple)) or len(pbc)!=3:
        reasons.append("invalid_pbc")
    else:
        if not all(is_bool(v) for v in pbc):
            reasons.append("pbc_not_boolean")
    if isinstance(elements,list) and isinstance(atomic_numbers,list):
        if len(elements)==len(atomic_numbers):
            for e,z in zip(elements,atomic_numbers):
                if not isinstance(e,str) or e not in ATOMIC_NUMBERS:
                    reasons.append("invalid_element_symbol")
                    break
                try:
                    z_int=int(float(z))
                except Exception:
                    reasons.append("invalid_atomic_number")
                    break
                if ATOMIC_NUMBERS[e]!=z_int:
                    reasons.append("element_atomic_number_mismatch")
                    break
    return len(reasons)==0,reasons

def property_audit(df,dataset):
    rows=[]
    for col in PROPERTY_COLUMNS[dataset]:
        if col not in df.columns:
            rows.append({
                "dataset":dataset,
                "property_column":col,
                "exists":False,
                "dtype":None,
                "total_rows":len(df),
                "nan_count":None,
                "non_null_count":None,
                "numeric_count":None,
                "non_numeric_count":None,
                "infinite_count":None
            })
            continue
        s=df[col]
        coerced=pd.to_numeric(s,errors="coerce")
        non_null=s.notna().sum()
        numeric=coerced.notna().sum()
        infinite=int(np.isinf(coerced.dropna().to_numpy(dtype=float)).sum())
        rows.append({
            "dataset":dataset,
            "property_column":col,
            "exists":True,
            "dtype":str(s.dtype),
            "total_rows":len(df),
            "nan_count":int(s.isna().sum()),
            "non_null_count":int(non_null),
            "numeric_count":int(numeric),
            "non_numeric_count":int(non_null-numeric),
            "infinite_count":infinite
        })
    return rows

def fidelity_rows(df,dataset,valid_mask):
    rows=[]
    total=len(df)
    structural_valid=int(valid_mask.sum())
    if dataset.startswith("JARVIS"):
        a=df["jarvis_optb88_bandgap_eV"].apply(lambda x: has_label(pd.Series({"x":x}),"x")) if "jarvis_optb88_bandgap_eV" in df.columns else pd.Series(False,index=df.index)
        b=df["jarvis_mbj_bandgap_eV"].apply(lambda x: has_label(pd.Series({"x":x}),"x")) if "jarvis_mbj_bandgap_eV" in df.columns else pd.Series(False,index=df.index)
        c=df["jarvis_hse_bandgap_eV"].apply(lambda x: has_label(pd.Series({"x":x}),"x")) if "jarvis_hse_bandgap_eV" in df.columns else pd.Series(False,index=df.index)
        masks={
            "OptB88 only":a&~b&~c,
            "OptB88 + MBJ":a&b&~c,
            "OptB88 + HSE":a&~b&c,
            "OptB88 + MBJ + HSE":a&b&c,
            "No standardized bandgap":~a&~b&~c
        }
    elif dataset=="C2DB":
        a=df["c2db_dft_bandgap_eV"].apply(lambda x: has_label(pd.Series({"x":x}),"x")) if "c2db_dft_bandgap_eV" in df.columns else pd.Series(False,index=df.index)
        b=df["c2db_hse_bandgap_eV"].apply(lambda x: has_label(pd.Series({"x":x}),"x")) if "c2db_hse_bandgap_eV" in df.columns else pd.Series(False,index=df.index)
        c=df["c2db_gw_bandgap_eV"].apply(lambda x: has_label(pd.Series({"x":x}),"x")) if "c2db_gw_bandgap_eV" in df.columns else pd.Series(False,index=df.index)
        masks={
            "DFT only":a&~b&~c,
            "DFT + HSE":a&b&~c,
            "DFT + GW":a&~b&c,
            "DFT + HSE + GW":a&b&c,
            "No standardized bandgap":~a&~b&~c
        }
    else:
        a=df["mp_bandgap_eV"].apply(lambda x: has_label(pd.Series({"x":x}),"x")) if "mp_bandgap_eV" in df.columns else pd.Series(False,index=df.index)
        masks={
            "Structure + MP bandgap":a,
            "Structure only / missing MP bandgap":~a
        }
    for name,mask in masks.items():
        count=int(mask.sum())
        complete=int((mask&valid_mask).sum())
        rows.append({
            "dataset":dataset,
            "fidelity_group":name,
            "total_rows":total,
            "group_rows":count,
            "group_percent":round(100*count/total,6) if total else 0.0,
            "structurally_valid_rows":complete,
            "structurally_valid_percent_of_group":round(100*complete/count,6) if count else 0.0,
            "structurally_valid_percent_of_dataset":round(100*complete/total,6) if total else 0.0
        })
    rows.append({
        "dataset":dataset,
        "fidelity_group":"ALL STRUCTURALLY VALID",
        "total_rows":total,
        "group_rows":structural_valid,
        "group_percent":round(100*structural_valid/total,6) if total else 0.0,
        "structurally_valid_rows":structural_valid,
        "structurally_valid_percent_of_group":100.0 if structural_valid else 0.0,
        "structurally_valid_percent_of_dataset":round(100*structural_valid/total,6) if total else 0.0
    })
    return rows

print("="*100)
print("STAGE B/C POST-STANDARDIZATION INTEGRITY AUDIT")
print("="*100)

schema_rows=[]
structure_rows=[]
property_rows=[]
fidelity_audit_rows=[]
invalid_rows=[]
report=[]
report.append("="*100)
report.append("STAGE B/C POST-STANDARDIZATION INTEGRITY AUDIT")
report.append("="*100)

for dataset,filename in FILES.items():
    path=os.path.join(OUT_DIR,filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing standardized dataset: {path}")
    print(f"\n{'='*100}\nAUDITING {dataset}\n{'='*100}")
    df=pd.read_csv(path,low_memory=False)
    total=len(df)
    missing_required=[c for c in REQUIRED_COLUMNS if c not in df.columns]
    extra_columns=[c for c in df.columns if c not in REQUIRED_COLUMNS]
    null_source=int(df["source"].isna().sum()) if "source" in df.columns else total
    null_source_id=int(df["source_id"].isna().sum()) if "source_id" in df.columns else total
    null_formula=int(df["formula"].isna().sum()) if "formula" in df.columns else total
    duplicate_source_id=int(df["source_id"].duplicated(keep=False).sum()) if "source_id" in df.columns else total
    source_values=sorted(df["source"].dropna().astype(str).unique().tolist()) if "source" in df.columns else []
    schema_rows.append({
        "dataset":dataset,
        "file":filename,
        "rows":total,
        "columns":len(df.columns),
        "required_columns_present":len(missing_required)==0,
        "missing_required_columns":";".join(missing_required),
        "extra_columns":";".join(extra_columns),
        "null_source":null_source,
        "null_source_id":null_source_id,
        "null_formula":null_formula,
        "duplicate_source_id_rows":duplicate_source_id,
        "source_values":";".join(source_values)
    })
    valid_mask=[]
    structural_counts={
        "valid":0,
        "invalid":0
    }
    for i,(idx,row) in enumerate(df.iterrows(),1):
        reasons=[]
        if "source" not in df.columns or is_missing(row.get("source")):
            reasons.append("missing_source")
        if "source_id" not in df.columns or is_missing(row.get("source_id")):
            reasons.append("missing_source_id")
        if "formula" not in df.columns or is_missing(row.get("formula")):
            reasons.append("missing_formula")
        if not missing_required:
            valid_structure,structure_reasons=validate_structure(row)
            if not valid_structure:
                reasons.extend(structure_reasons)
        else:
            reasons.append("missing_required_structural_columns")
        valid=len(reasons)==0
        valid_mask.append(valid)
        if valid:
            structural_counts["valid"]+=1
        else:
            structural_counts["invalid"]+=1
            invalid_rows.append({
                "dataset":dataset,
                "row_index":idx,
                "source":row.get("source",np.nan),
                "source_id":row.get("source_id",np.nan),
                "formula":row.get("formula",np.nan),
                "failure_reasons":";".join(sorted(set(reasons)))
            })
        if i%5000==0 or i==total:
            print(f"Processed {i:,}/{total:,} | valid={structural_counts['valid']:,} | invalid={structural_counts['invalid']:,}")
    valid_mask=pd.Series(valid_mask,index=df.index)
    structure_rows.append({
        "dataset":dataset,
        "total_rows":total,
        "structurally_valid_rows":structural_counts["valid"],
        "structurally_invalid_rows":structural_counts["invalid"],
        "structurally_valid_percent":round(100*structural_counts["valid"]/total,6) if total else 0.0,
        "structurally_invalid_percent":round(100*structural_counts["invalid"]/total,6) if total else 0.0
    })
    property_rows.extend(property_audit(df,dataset))
    fidelity_audit_rows.extend(fidelity_rows(df,dataset,valid_mask))
    report.append(f"\n{dataset}")
    report.append(f"File: {filename}")
    report.append(f"Rows: {total:,}")
    report.append(f"Columns: {len(df.columns):,}")
    report.append(f"Missing required columns: {len(missing_required)}")
    report.append(f"Duplicate source_id rows: {duplicate_source_id:,}")
    report.append(f"Null source: {null_source:,}")
    report.append(f"Null source_id: {null_source_id:,}")
    report.append(f"Null formula: {null_formula:,}")
    report.append(f"Structurally valid: {structural_counts['valid']:,} ({100*structural_counts['valid']/total:.6f}%)")
    report.append(f"Structurally invalid: {structural_counts['invalid']:,} ({100*structural_counts['invalid']/total:.6f}%)")
    print(f"{dataset} complete")

schema_df=pd.DataFrame(schema_rows)
structure_df=pd.DataFrame(structure_rows)
property_df=pd.DataFrame(property_rows)
fidelity_df=pd.DataFrame(fidelity_audit_rows)
invalid_df=pd.DataFrame(invalid_rows)

schema_path=os.path.join(OUT_DIR,"STAGE_BC_SCHEMA_AUDIT.csv")
structure_path=os.path.join(OUT_DIR,"STAGE_BC_STRUCTURE_AUDIT.csv")
property_path=os.path.join(OUT_DIR,"STAGE_BC_PROPERTY_AUDIT.csv")
fidelity_path=os.path.join(OUT_DIR,"STAGE_BC_FIDELITY_AUDIT.csv")
invalid_path=os.path.join(OUT_DIR,"STAGE_BC_INVALID_ROWS.csv")
report_path=os.path.join(OUT_DIR,"STAGE_BC_AUDIT_REPORT.txt")

schema_df.to_csv(schema_path,index=False)
structure_df.to_csv(structure_path,index=False)
property_df.to_csv(property_path,index=False)
fidelity_df.to_csv(fidelity_path,index=False)
invalid_df.to_csv(invalid_path,index=False)

total_all=int(structure_df["total_rows"].sum())
valid_all=int(structure_df["structurally_valid_rows"].sum())
invalid_all=int(structure_df["structurally_invalid_rows"].sum())

report.append("\n"+"="*100)
report.append("GLOBAL SUMMARY")
report.append("="*100)
report.append(f"Total records audited: {total_all:,}")
report.append(f"Structurally valid: {valid_all:,} ({100*valid_all/total_all:.6f}%)")
report.append(f"Structurally invalid: {invalid_all:,} ({100*invalid_all/total_all:.6f}%)")
report.append(f"Invalid rows written to audit: {len(invalid_df):,}")
report.append("\nOUTPUT FILES")
report.append("STAGE_BC_SCHEMA_AUDIT.csv")
report.append("STAGE_BC_STRUCTURE_AUDIT.csv")
report.append("STAGE_BC_PROPERTY_AUDIT.csv")
report.append("STAGE_BC_FIDELITY_AUDIT.csv")
report.append("STAGE_BC_INVALID_ROWS.csv")

with open(report_path,"w") as f:
    f.write("\n".join(report))

print("\n"+"="*100)
print("STAGE B/C AUDIT COMPLETE")
print("="*100)
print(f"Total records audited: {total_all:,}")
print(f"Structurally valid: {valid_all:,}")
print(f"Structurally invalid: {invalid_all:,}")
print(f"\nWrote: {report_path}")
print(f"Wrote: {schema_path}")
print(f"Wrote: {structure_path}")
print(f"Wrote: {property_path}")
print(f"Wrote: {fidelity_path}")
print(f"Wrote: {invalid_path}")
