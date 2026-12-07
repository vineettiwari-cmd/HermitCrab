#!/usr/bin/env python3
"""
Puts the HermitCrab data and models from Zenodo (DOI 10.5281/zenodo.24919779)
where the scripts in this repository expect them.

Either download the files from https://doi.org/10.5281/zenodo.24919779 into a
folder (e.g. ./zenodo_download) and run

    python setup_data.py --from ./zenodo_download

or let the script download them:

    python setup_data.py --download

Only the data/, models/ and logs/ folders of this repository are written to.
Existing files are kept unless --overwrite is given.
"""
import argparse, gzip, hashlib, os, shutil, sys, tempfile, urllib.request, zipfile

RECORD = "24919779"
REPO = os.path.dirname(os.path.abspath(__file__))

# zip file -> (folder inside the zip, destination in this repository, how)
#   "tree": copy the folder's contents to the destination
#   "runs": each sub-folder (one per run) goes to destination/<run>; loose files too
LAYOUT = {
    "data_teacher.zip":  ("teacher",  "data/teacher", "tree"),
    "data_student.zip":  ("student",  "data/composition", "tree"),
    "data_splits.zip":   ("splits",   "data/splits", "tree"),
    "data_logs.zip":     ("logs",     "logs", "tree"),
    "models_teacher_final.zip":            ("teacher_final", "models/alignn_teacher_fidelity", "tree"),
    "models_teacher_final_embeddings.zip": ("teacher_final_embeddings", "models/alignment/teacher_embeddings_alignn_fidelity", "tree"),
    "models_teacher_old.zip":              ("teacher_old", "models/alignn_teacher", "tree"),
    "models_teacher_old_embeddings.zip":   ("teacher_old_embeddings", "models/alignment/teacher_embeddings", "tree"),
    "models_student_stageA.zip":           ("student_stageA", "models/crabnet_student", "tree"),
    "models_distilled_final.zip":          ("distilled_final", "models/alignment", "runs"),
    "models_ablations.zip":                ("ablations", "models/alignment", "runs"),
    "models_tuning.zip":                   ("tuning", "models/alignment", "runs"),
    "models_benchmarks_rubtsov_matbench.zip": ("benchmarks_rubtsov_matbench", "models/rubtsov", "tree"),
    "models_baselines.zip":                ("baselines", "models/baselines", "tree"),
}
EXTRA = ["data_DATA_SOURCES.md", "MANIFEST.csv"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--from", dest="src", help="folder holding the downloaded Zenodo files")
g.add_argument("--download", action="store_true", help="download the files from Zenodo first")
ap.add_argument("--only", nargs="+", metavar="ZIP", help="only these zip files, e.g. data_teacher.zip models_distilled_final.zip")
ap.add_argument("--overwrite", action="store_true", help="replace files that already exist")
ap.add_argument("--base-url", default=f"https://zenodo.org/records/{RECORD}/files", help=argparse.SUPPRESS)
a = ap.parse_args()

wanted = a.only or list(LAYOUT)
unknown = [w for w in wanted if w not in LAYOUT]
if unknown: sys.exit(f"unknown file(s): {', '.join(unknown)}. Choose from: {', '.join(LAYOUT)}")

if a.download:
    src = os.path.join(REPO, "zenodo_download"); os.makedirs(src, exist_ok=True)
    for name in wanted + EXTRA:
        dst = os.path.join(src, name)
        if os.path.exists(dst): print(f"have      {name}"); continue
        url = f"{a.base_url}/{name}?download=1"
        print(f"download  {name} ...", flush=True)
        try:
            with urllib.request.urlopen(url) as r, open(dst + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 8 * 2**20)
            os.replace(dst + ".part", dst)
        except Exception as e:
            if os.path.exists(dst + ".part"): os.remove(dst + ".part")
            print(f"          failed ({e})" + ("" if name in EXTRA else "; download it by hand from https://doi.org/10.5281/zenodo.24919779"))
else:
    src = os.path.abspath(os.path.expanduser(a.src))

# verify checksums when MANIFEST.csv is present
manifest = {}
mpath = os.path.join(src, "MANIFEST.csv")
if os.path.exists(mpath):
    import csv
    for row in csv.DictReader(open(mpath)):
        manifest[os.path.basename(row["path"])] = row["sha256"]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 2**20), b""): h.update(chunk)
    return h.hexdigest()

def place(src_file, dst_file):
    """Copy one file, un-gzipping *.csv.gz; returns True if written."""
    if dst_file.endswith(".csv.gz"): dst_file = dst_file[:-3]
    if os.path.exists(dst_file) and not a.overwrite: return False
    os.makedirs(os.path.dirname(dst_file), exist_ok=True)
    if src_file.endswith(".csv.gz"):
        with gzip.open(src_file, "rb") as fi, open(dst_file, "wb") as fo: shutil.copyfileobj(fi, fo, 8 * 2**20)
    else:
        shutil.copy2(src_file, dst_file)
    return True

missing, done = [], 0
for name in wanted:
    zpath = os.path.join(src, name)
    if not os.path.exists(zpath): missing.append(name); continue
    inner, dest, how = LAYOUT[name]
    if name in manifest and sha256(zpath) != manifest[name]:
        print(f"WARNING   {name}: checksum differs from MANIFEST.csv (incomplete download?)")
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zpath) as z:
            for m in z.namelist():                      # refuse unsafe paths
                if m.startswith("/") or ".." in m.split("/"): sys.exit(f"unsafe path in {name}: {m}")
            z.extractall(tmp)
        root = os.path.join(tmp, inner)
        if not os.path.isdir(root): sys.exit(f"{name}: expected a folder '{inner}' inside the zip")
        written = skipped = 0
        for dp, _, fns in os.walk(root):
            for fn in fns:
                s = os.path.join(dp, fn)
                rel = os.path.relpath(s, root)             # "runs" and "tree" both keep the sub-path
                if place(s, os.path.join(REPO, dest, rel)): written += 1
                else: skipped += 1
        done += 1
        print(f"placed    {name:40s} -> {dest}/  ({written} files" + (f", {skipped} already present" if skipped else "") + ")")

ds = os.path.join(src, "data_DATA_SOURCES.md")
if os.path.exists(ds): shutil.copy2(ds, os.path.join(REPO, "data", "DATA_SOURCES.md"))
print(f"\n{done} of {len(wanted)} archives placed in {REPO}")
if missing:
    print("not found (download these from https://doi.org/10.5281/zenodo.24919779):")
    for m in missing: print("   ", m)
