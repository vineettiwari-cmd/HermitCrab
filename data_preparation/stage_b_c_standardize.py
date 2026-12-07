import os
import json
import math
import pandas as pd
from pymatgen.core import Element
BASE=str(__import__('pathlib').Path(__file__).resolve().parents[0]) + "/"
IN_DIR=f"{BASE}/CLEAN_TEACHER_DATA"
OUT_DIR=f"{BASE}/STANDARDIZED_TEACHER_DATA"
os.makedirs(OUT_DIR,exist_ok=True)
FILES={
"C2DB":"CLEAN_C2DB.csv",
"JARVIS_2D":"CLEAN_JARVIS_2D.csv",
"JARVIS_3D":"CLEAN_JARVIS_3D.csv",
"MATERIALS_PROJECT":"CLEAN_MATERIALS_PROJECT.csv"
}
def load(name):
    path=f"{IN_DIR}/{FILES[name]}"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path,low_memory=False)
def require_columns(df,columns,name):
    missing=[c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
def apply_rename_with_report(df,rename,name):
    found={k:v for k,v in rename.items() if k in df.columns}
    missing=[k for k in rename if k not in df.columns]
    print(f"\n{name} RENAME AUDIT")
    print(f"Applied ({len(found)}): {found}")
    if missing:
        print(f"NOT FOUND ({len(missing)}): {missing}")
    return df.rename(columns=found)
def normalize_standard_ids(df,name):
    require_columns(df,["source_id"],name)
    df=df.copy()
    df["source"]=name
    df["source_id"]=df["source_id"].astype(str).str.strip()
    bad=df["source_id"].isin(["","nan","None","NaN"])
    if bad.any():
        raise ValueError(f"{name} contains {bad.sum()} invalid source_id values after Stage A")
    return df
def normalize_jarvis(df,name):
    df=normalize_standard_ids(df,name)
    require_columns(df,["formula","n_atoms","elements","atomic_numbers","positions","cell","pbc"],name)
    rename={
        "optb88vdw_bandgap_eV":"jarvis_optb88_bandgap_eV",
        "mbj_bandgap_eV":"jarvis_mbj_bandgap_eV",
        "hse_bandgap_eV":"jarvis_hse_bandgap_eV",
        "formation_energy_peratom_eV":"jarvis_formation_energy_per_atom_eV",
        "ehull_eV":"jarvis_energy_above_hull_eV",
        "optb88vdw_total_energy_eV":"jarvis_optb88_total_energy_eV",
        "magmom":"jarvis_magmom",
        "bulk_modulus_kv_GPa":"jarvis_bulk_modulus_kv_GPa",
        "shear_modulus_gv_GPa":"jarvis_shear_modulus_gv_GPa",
        "avg_elec_mass":"jarvis_avg_electron_mass",
        "avg_hole_mass":"jarvis_avg_hole_mass",
        "exfoliation_energy":"jarvis_exfoliation_energy"
    }
    return apply_rename_with_report(df,rename,name)
def normalize_c2db(df):
    df=normalize_standard_ids(df,"C2DB")
    require_columns(df,["formula","natoms","chemical_symbols","atomic_numbers","positions","cell","pbc"],"C2DB")
    df=df.rename(columns={
        "natoms":"n_atoms",
        "chemical_symbols":"elements"
    })
    rename={
        "gap":"c2db_dft_bandgap_eV",
        "gap_hse":"c2db_hse_bandgap_eV",
        "gap_gw":"c2db_gw_bandgap_eV",
        "gap_dir":"c2db_dft_direct_bandgap_eV",
        "gap_dir_hse":"c2db_hse_direct_bandgap_eV",
        "gap_dir_gw":"c2db_gw_direct_bandgap_eV",
        "gap_dir_nosoc":"c2db_dft_direct_bandgap_nosoc_eV",
        "hform":"c2db_formation_energy_eV",
        "ehull":"c2db_energy_above_hull_eV",
        "energy":"c2db_total_energy_eV",
        "thickness":"c2db_thickness_A",
        "cbm":"c2db_dft_cbm_eV",
        "cbm_hse":"c2db_hse_cbm_eV",
        "cbm_gw":"c2db_gw_cbm_eV",
        "vbm":"c2db_dft_vbm_eV",
        "vbm_hse":"c2db_hse_vbm_eV",
        "vbm_gw":"c2db_gw_vbm_eV"
    }
    return apply_rename_with_report(df,rename,"C2DB")
def finite_vector(x,n):
    return isinstance(x,list) and len(x)==n and all(isinstance(v,(int,float)) and math.isfinite(float(v)) for v in x)
def finite_matrix(x,rows,cols):
    return isinstance(x,list) and len(x)==rows and all(finite_vector(r,cols) for r in x)
def extract_mp_structure(value):
    if pd.isna(value):
        return None,"missing_structure"
    try:
        data=json.loads(value) if isinstance(value,str) else value
    except Exception:
        return None,"invalid_structure_json"
    lattice=data.get("lattice")
    sites=data.get("sites")
    if not isinstance(lattice,dict) or not isinstance(sites,list) or not sites:
        return None,"missing_lattice_or_sites"
    cell=lattice.get("matrix")
    pbc=lattice.get("pbc",[True,True,True])
    if not finite_matrix(cell,3,3):
        return None,"invalid_cell"
    if not isinstance(pbc,list) or len(pbc)!=3 or not all(isinstance(v,bool) for v in pbc):
        return None,"invalid_pbc"
    elements=[]
    atomic_numbers=[]
    positions=[]
    for site in sites:
        species=site.get("species")
        xyz=site.get("xyz")
        if not isinstance(species,list) or len(species)!=1:
            return None,"disordered_or_invalid_species"
        species_entry=species[0]
        element=species_entry.get("element")
        occu=species_entry.get("occu")
        if not isinstance(element,str) or not element.strip():
            return None,"invalid_element"
        if not isinstance(occu,(int,float)) or not math.isfinite(float(occu)) or abs(float(occu)-1.0)>1e-8:
            return None,"partial_occupancy"
        if not finite_vector(xyz,3):
            return None,"invalid_position"
        try:
            atomic_number=int(Element(element).Z)
        except Exception:
            return None,"unknown_element"
        elements.append(element)
        atomic_numbers.append(atomic_number)
        positions.append([float(v) for v in xyz])
    return {
        "n_atoms":len(elements),
        "elements":elements,
        "atomic_numbers":atomic_numbers,
        "positions":positions,
        "cell":[[float(v) for v in r] for r in cell],
        "pbc":pbc
    },None
def normalize_materials_project(df):
    df=df.copy()
    if "source_id" not in df.columns:
        if "material_id" not in df.columns:
            raise ValueError("MATERIALS_PROJECT missing both source_id and material_id")
        df["source_id"]=df["material_id"].astype(str).str.strip()
    formula_col="formula" if "formula" in df.columns else "formula_pretty" if "formula_pretty" in df.columns else None
    if formula_col is None:
        raise ValueError("MATERIALS_PROJECT missing both formula and formula_pretty")
    require_columns(df,["source_id","structure"],"MATERIALS_PROJECT")
    rows=[]
    failures=[]
    total=len(df)
    for i,(idx,row) in enumerate(df.iterrows(),1):
        sid=row["source_id"]
        try:
            sid=str(sid).strip()
            if sid in ["","nan","None","NaN"]:
                failures.append({"row_index":idx,"source_id":row.get("material_id"),"reason":"invalid_source_id"})
            else:
                extracted,reason=extract_mp_structure(row["structure"])
                if extracted is None:
                    failures.append({"row_index":idx,"source_id":sid,"reason":reason})
                else:
                    record=row.to_dict()
                    record["source"]="MATERIALS_PROJECT"
                    record["source_id"]=sid
                    record["formula"]=str(row[formula_col]).strip()
                    record["n_atoms"]=extracted["n_atoms"]
                    record["elements"]=json.dumps(extracted["elements"],separators=(",",":"))
                    record["atomic_numbers"]=json.dumps(extracted["atomic_numbers"],separators=(",",":"))
                    record["positions"]=json.dumps(extracted["positions"],separators=(",",":"))
                    record["cell"]=json.dumps(extracted["cell"],separators=(",",":"))
                    record["pbc"]=json.dumps(extracted["pbc"],separators=(",",":"))
                    rows.append(record)
        except Exception as e:
            failures.append({"row_index":idx,"source_id":row.get("material_id",sid),"reason":f"exception:{type(e).__name__}:{e}"})
        if i%5000==0 or i==total:
            print(f"Processed {i:,}/{total:,} | ok={len(rows):,} | failed={len(failures):,}")
    failures_path=f"{OUT_DIR}/MATERIALS_PROJECT_STAGE_B_FAILURES.csv"
    if failures:
        pd.DataFrame(failures).to_csv(failures_path,index=False)
        print(f"MP extraction failures: {len(failures):,}")
        print(f"Wrote: {failures_path}")
    else:
        print("MP extraction failures: 0")
    out=pd.DataFrame(rows)
    rename={
        "band_gap":"mp_bandgap_eV",
        "formation_energy_per_atom":"mp_formation_energy_per_atom_eV",
        "energy_above_hull":"mp_energy_above_hull_eV",
        "density":"mp_density",
        "volume":"mp_volume"
    }
    return apply_rename_with_report(out,rename,"MATERIALS_PROJECT")
def ensure_standard_structure(df,name):
    required=["source","source_id","formula","n_atoms","elements","atomic_numbers","positions","cell","pbc"]
    require_columns(df,required,name)
    return df
def write_dataset(df,name):
    df=ensure_standard_structure(df,name)
    path=f"{OUT_DIR}/STANDARDIZED_{name}.csv"
    df.to_csv(path,index=False)
    print(f"\n{name} RESULT")
    print(f"Rows written: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")
    print(f"Wrote: {path}")
def main():
    print("="*100)
    print("STAGE B — STRUCTURAL STANDARDIZATION + STAGE C PROPERTY SEMANTICS")
    print("="*100)
    c2db=normalize_c2db(load("C2DB"))
    write_dataset(c2db,"C2DB")
    jarvis2d=normalize_jarvis(load("JARVIS_2D"),"JARVIS_2D")
    write_dataset(jarvis2d,"JARVIS_2D")
    jarvis3d=normalize_jarvis(load("JARVIS_3D"),"JARVIS_3D")
    write_dataset(jarvis3d,"JARVIS_3D")
    mp=normalize_materials_project(load("MATERIALS_PROJECT"))
    write_dataset(mp,"MATERIALS_PROJECT")
    print("\n"+"="*100)
    print("STAGE B/C COMPLETE")
    print("="*100)
if __name__=="__main__":
    main()
