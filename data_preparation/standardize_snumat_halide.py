import os
import json
import ast
import math
import numpy as np
import pandas as pd
BASE_DIR=os.path.dirname(os.path.abspath(__file__))
DATA_DIR=os.path.join(BASE_DIR,"STANDARDIZED_TEACHER_DATA")
PERIODIC_TABLE={"H":1,"He":2,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Ne":10,"Na":11,"Mg":12,"Al":13,"Si":14,"P":15,"S":16,"Cl":17,"Ar":18,"K":19,"Ca":20,"Sc":21,"Ti":22,"V":23,"Cr":24,"Mn":25,"Fe":26,"Co":27,"Ni":28,"Cu":29,"Zn":30,"Ga":31,"Ge":32,"As":33,"Se":34,"Br":35,"Kr":36,"Rb":37,"Sr":38,"Y":39,"Zr":40,"Nb":41,"Mo":42,"Tc":43,"Ru":44,"Rh":45,"Pd":46,"Ag":47,"Cd":48,"In":49,"Sn":50,"Sb":51,"Te":52,"I":53,"Xe":54,"Cs":55,"Ba":56,"La":57,"Ce":58,"Pr":59,"Nd":60,"Pm":61,"Sm":62,"Eu":63,"Gd":64,"Tb":65,"Dy":66,"Ho":67,"Er":68,"Tm":69,"Yb":70,"Lu":71,"Hf":72,"Ta":73,"W":74,"Re":75,"Os":76,"Ir":77,"Pt":78,"Au":79,"Hg":80,"Tl":81,"Pb":82,"Bi":83,"Po":84,"At":85,"Rn":86,"Fr":87,"Ra":88,"Ac":89,"Th":90,"Pa":91,"U":92,"Np":93,"Pu":94,"Am":95,"Cm":96,"Bk":97,"Cf":98,"Es":99,"Fm":100,"Md":101,"No":102,"Lr":103,"Rf":104,"Db":105,"Sg":106,"Bh":107,"Hs":108,"Mt":109,"Ds":110,"Rg":111,"Cn":112,"Nh":113,"Fl":114,"Mc":115,"Lv":116,"Ts":117,"Og":118}
PERIODIC_TABLE["D"]=1
PERIODIC_TABLE["T"]=1
def parse_value(value):
    if isinstance(value,(dict,list)):
        return value
    if pd.isna(value):
        raise ValueError("atoms_missing")
    text=str(value).strip()
    if not text:
        raise ValueError("atoms_empty")
    try:
        return json.loads(text)
    except Exception:
        try:
            return ast.literal_eval(text)
        except Exception as e:
            raise ValueError(f"atoms_unparseable:{e}")
def find_key(data,keys):
    for key in keys:
        if key in data:
            return data[key]
    return None
def normalize_bool_list(value):
    if value is None:
        return [True,True,True]
    if isinstance(value,np.ndarray):
        value=value.tolist()
    if not isinstance(value,(list,tuple)) or len(value)!=3:
        raise ValueError("invalid_pbc")
    return [bool(x) for x in value]
def extract_structure(atoms_value):
    data=parse_value(atoms_value)
    if not isinstance(data,dict):
        raise ValueError("atoms_not_dict")
    elements=find_key(data,["elements","symbols","species"])
    cell=find_key(data,["lattice_mat","cell","lattice","lattice_matrix"])
    coords=find_key(data,["coords","positions","cart_coords","frac_coords"])
    pbc=find_key(data,["pbc","periodic_boundary_conditions"])
    if elements is None:
        raise ValueError("missing_elements")
    if cell is None:
        raise ValueError("missing_cell")
    if coords is None:
        raise ValueError("missing_coordinates")
    elements=[str(x).strip() for x in elements]
    if not elements or any(not x for x in elements):
        raise ValueError("invalid_elements")
    atomic_numbers=[]
    for element in elements:
        if element not in PERIODIC_TABLE:
            raise ValueError(f"unknown_element:{element}")
        atomic_numbers.append(PERIODIC_TABLE[element])
    cell=np.asarray(cell,dtype=float)
    coords=np.asarray(coords,dtype=float)
    if cell.shape!=(3,3):
        raise ValueError(f"invalid_cell_shape:{cell.shape}")
    if coords.ndim!=2 or coords.shape[1]!=3:
        raise ValueError(f"invalid_coordinate_shape:{coords.shape}")
    if len(elements)!=len(coords):
        raise ValueError("elements_coordinates_length_mismatch")
    if not np.isfinite(cell).all():
        raise ValueError("nonfinite_cell")
    if not np.isfinite(coords).all():
        raise ValueError("nonfinite_coordinates")
    determinant=float(np.linalg.det(cell))
    if not math.isfinite(determinant) or abs(determinant)<1e-12:
        raise ValueError("invalid_cell_volume")
    cartesian=data.get("cartesian")
    if cartesian is None:
        coordinate_type=str(data.get("coordinate_type","")).strip().lower()
        if coordinate_type in {"fractional","direct","frac"}:
            cartesian=False
        else:
            cartesian=True
    if not bool(cartesian):
        coords=np.matmul(coords,cell)
    pbc=normalize_bool_list(pbc)
    return {"n_atoms":len(elements),"elements":elements,"atomic_numbers":atomic_numbers,"positions":coords.tolist(),"cell":cell.tolist(),"pbc":pbc}
def json_compact(value):
    return json.dumps(value,separators=(",",":"))
def standardize_file(input_name,output_name,dataset_name,id_candidates):
    input_path=os.path.join(DATA_DIR,input_name)
    output_path=os.path.join(DATA_DIR,output_name)
    print("="*100)
    print(f"STANDARDIZING {dataset_name}")
    print("="*100)
    if not os.path.exists(input_path):
        raise FileNotFoundError(input_path)
    df=pd.read_csv(input_path)
    print(f"Input: {input_path}")
    print(f"Rows loaded: {len(df):,}")
    if "atoms" not in df.columns:
        raise ValueError(f"{dataset_name} missing required 'atoms' column")
    id_col=next((c for c in id_candidates if c in df.columns),None)
    if id_col is None:
        raise ValueError(f"{dataset_name} missing identifier column; checked {id_candidates}")
    if "formula" not in df.columns:
        raise ValueError(f"{dataset_name} missing required 'formula' column")
    failures=[]
    total=len(df)
    for i,(idx,row) in enumerate(df.iterrows(),1):
        try:
            structure=extract_structure(row["atoms"])
            source_id=row[id_col]
            if pd.isna(source_id) or not str(source_id).strip():
                raise ValueError("missing_source_id")
            formula=row["formula"]
            if pd.isna(formula) or not str(formula).strip():
                raise ValueError("missing_formula")
            df.at[idx,"source"]=dataset_name
            df.at[idx,"source_id"]=str(source_id).strip()
            df.at[idx,"formula"]=str(formula).strip()
            df.at[idx,"n_atoms"]=structure["n_atoms"]
            df.at[idx,"elements"]=json_compact(structure["elements"])
            df.at[idx,"atomic_numbers"]=json_compact(structure["atomic_numbers"])
            df.at[idx,"positions"]=json_compact(structure["positions"])
            df.at[idx,"cell"]=json_compact(structure["cell"])
            df.at[idx,"pbc"]=json_compact(structure["pbc"])
        except Exception as e:
            failures.append({"row_index":idx,"source_id":row.get(id_col,pd.NA),"reason":str(e)})
        if i%5000==0 or i==total:
            print(f"Processed {i:,}/{total:,} | success={i-len(failures):,} | failed={len(failures):,}")
    if failures:
        failure_path=os.path.join(DATA_DIR,f"{dataset_name}_STRUCTURE_STANDARDIZATION_FAILURES.csv")
        pd.DataFrame(failures).to_csv(failure_path,index=False)
        print(f"FAILED: {len(failures):,}")
        print(f"Failure audit: {failure_path}")
        raise RuntimeError(f"{dataset_name} standardization stopped because {len(failures)} structures failed parsing")
    required=["source","source_id","formula","n_atoms","elements","atomic_numbers","positions","cell","pbc"]
    remaining=[c for c in df.columns if c not in required]
    df=df[required+remaining]
    df.to_csv(output_path,index=False)
    print()
    print("RESULT")
    print(f"Rows written: {len(df):,}")
    print(f"Columns written: {len(df.columns):,}")
    print(f"Output: {output_path}")
    return len(df),len(df.columns)
print("="*100)
print("SNUMAT + JARVIS HALIDE STRUCTURAL STANDARDIZATION")
print("="*100)
results={}
results["SNUMAT"]=standardize_file("clean_SNUMAT.csv","STANDARDIZED_SNUMAT.csv","SNUMAT",["source_id","id"])
results["JARVIS_HALIDE_PEROVSKITES"]=standardize_file("clean_JARVIS_halide_perovskites.csv","STANDARDIZED_JARVIS_halide_perovskites.csv","JARVIS_HALIDE_PEROVSKITES",["source_id","id"])
print()
print("="*100)
print("STANDARDIZATION COMPLETE")
print("="*100)
for name,(rows,cols) in results.items():
    print(f"{name}: rows={rows:,} columns={cols:,}")
