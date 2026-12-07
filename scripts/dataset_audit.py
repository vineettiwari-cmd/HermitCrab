#!/usr/bin/env python3
"""
READ-ONLY audit of every dataset in the project: sizes, tiers, sources, methods, splits, overlaps.

    conda activate alignn_train            # any env with pandas (torch optional)
    cd ~/material_discovery_gnn/scripts
    python3 dataset_audit.py                     # project at ~/material_discovery_gnn
    python3 dataset_audit.py /path/to/project    # other location

It never modifies, moves or deletes anything. Its only output is a NEW report file
    <project>/DATASET_AUDIT_<date-time>.md
(also printed to the screen). Send me that file.

What it reports
  1. Every data file under data/ (and raw-data folders anywhere in the project): size, rows, columns.
  2. Each split family it finds (master_*, student_*, teacher_*, plain train/val/test):
       rows, unique compositions, tier counts, band-gap statistics per tier,
       SOURCE database per row and per tier, computational METHOD per tier,
       rows with a crystal structure.
     Source comes from a source-like column if one exists; otherwise it is INFERRED from material IDs
     (mp-..., JVASP-..., oqmd...), SNUMAT-style columns (Band_gap_HSE / Band_gap_GGA) and file names.
     Inferred sources are marked as such.
  3. Split integrity: composition overlap between train / val / test, within and across families
     (teacher train vs student val/test = leakage check).
  4. Teacher graph caches and teacher embedding packs: rows, tiers, compositions.
  5. Model configurations actually saved on disk (architecture, lr, batch size ...).
  6. A check table: every dataset number quoted in the paper vs what is on disk.
"""
import os
import re
import sys
import json
import glob
import datetime
from collections import Counter, defaultdict

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/material_discovery_gnn")
OUT = []
NOW = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def w(s=""):
    OUT.append(str(s))
    print(s)


def tbl(rows, cols):
    if not rows:
        w("_none_")
        w()
        return
    w("| " + " | ".join(cols) + " |")
    w("|" + "---|" * len(cols))
    for r in rows:
        w("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    w()


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:  # never stop the audit
        w(f"_could not read: {type(e).__name__}: {str(e)[:200]}_")
        w()
        return None


# ------------------------------------------------------------------ column detection
STRUCT_HINTS = ("positions", "cell", "atoms", "structure", "lattice", "cif", "poscar", "frac_coords", "coords")


def find_col(cols, exact=(), contains=(), exclude=()):
    low = {c.lower(): c for c in cols}
    for e in exact:
        if e.lower() in low:
            return low[e.lower()]
    for c in cols:
        cl = c.lower()
        if any(k in cl for k in contains) and not any(x in cl for x in exclude):
            return c
    return None


def detect(cols):
    return {
        "target": find_col(cols, ("bandgap_value", "bandgap_eV", "band_gap", "bandgap", "gap"), ("bandgap", "band_gap"),
                           exclude=("hse", "gga", "pbe", "mbj", "method", "type", "source")),
        "tier": find_col(cols, ("tier", "fidelity_tier", "fidelity")),
        "formula": find_col(cols, ("formula_norm", "formula", "reduced_formula", "composition")),
        "comp": find_col(cols, ("composition_group_id",), ("composition_id", "comp_id")),
        "source": find_col(cols, ("source", "source_db", "source_database", "database", "data_source", "dataset", "origin", "db"),
                           ("source", "database", "provenance", "origin"), exclude=("method",)),
        "method": find_col(cols, ("method", "bandgap_method", "functional", "calc_method", "xc", "level_of_theory", "fidelity_method"),
                           ("method", "functional", "xc_", "level_of_theory")),
        "id": find_col(cols, ("material_id", "source_id", "jid", "mp_id", "mpid", "id", "uid", "entry_id", "snumat_id", "c2db_id"),
                       ("material_id", "jid", "mp_id", "_id"), exclude=("composition", "group")),
        "struct": [c for c in cols if c.lower() in ("elements", "positions", "cell", "pbc")
                   or any(h in c.lower() for h in STRUCT_HINTS)],
    }


ID_PATTERNS = [  # (regex on the id string, source name)
    (r"^mp-\d+|^mvc-\d+", "Materials Project"),
    (r"^jvasp-\d+", "JARVIS-DFT"),
    (r"oqmd", "OQMD"),
    (r"^aflow|^aflow:", "AFLOW"),
    (r"c2db", "C2DB"),
    (r"snumat", "SNUMAT"),
    (r"perov|halide", "JARVIS halide perovskites"),
    (r"^gnome|^alex", "GNoME/Alexandria"),
]
NAME_PATTERNS = [
    ("c2db", "C2DB"), ("snumat", "SNUMAT"), ("perov", "Halide perovskites"), ("halide", "Halide perovskites"),
    ("dft_2d", "JARVIS-DFT 2D"), ("jarvis_2d", "JARVIS-DFT 2D"), ("jarvis2d", "JARVIS-DFT 2D"),
    ("dft_3d", "JARVIS-DFT 3D"), ("jarvis_3d", "JARVIS-DFT 3D"), ("jarvis3d", "JARVIS-DFT 3D"), ("jarvis", "JARVIS"),
    ("materials_project", "Materials Project"), ("mp_", "Materials Project"), ("mp-", "Materials Project"),
    ("oqmd", "OQMD"), ("aflow", "AFLOW"), ("matbench", "Matbench"),
]


def infer_source(df, cols):
    """Row-wise source: explicit column > id pattern > SNUMAT-style columns. Returns (Series, how)."""
    d = detect(cols)
    if d["source"] is not None:
        return df[d["source"]].astype(str).fillna("NaN"), f"column '{d['source']}'"
    src = pd.Series(["unknown"] * len(df), index=df.index, dtype=object)
    how = []
    idc = d["id"]
    if idc is not None:
        s = df[idc].astype(str).str.lower()
        for pat, name in ID_PATTERNS:
            m = s.str.contains(pat, regex=True, na=False) & (src == "unknown")
            src[m] = name
        how.append(f"id column '{idc}' (inferred)")
    snu = [c for c in cols if c.lower() in ("band_gap_hse", "band_gap_gga")]
    if snu:
        m = df[snu].notna().any(axis=1) & (src == "unknown")
        src[m] = "SNUMAT-style columns (inferred)"
        how.append(f"non-empty {snu} (inferred)")
    return src, ("; ".join(how) or "no source column and no recognisable id -> unknown")


TIER_NAME = {"NAN": "(no label)", "": "(no label)", "-1": "(no label)", "TIER_1": "T1", "TIER1": "T1", "TIER_1_LOW": "T1", "TIER1_LOW": "T1", "1": "T1", "0": "T1",
             "TIER_2": "T2", "TIER2": "T2", "TIER_2_MEDIUM": "T2", "TIER2_MEDIUM": "T2", "2": "T2",
             "TIER_3": "T3", "TIER3": "T3", "TIER_3_HIGH": "T3", "TIER3_HIGH": "T3", "3": "T3"}


def tiers(series):
    return series.astype(str).str.strip().str.upper().map(lambda t: TIER_NAME.get(t, t))


def count_lines(path):
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            n += chunk.count(b"\n")
    return max(0, n - 1)


def norm_formula(f):
    """Order-independent formula key without pymatgen: element -> amount normalised to sum 1."""
    if not isinstance(f, str):
        return None
    toks = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", f)
    if not toks:
        return None
    amt = defaultdict(float)
    for el, n in toks:
        amt[el] += float(n) if n else 1.0
    tot = sum(amt.values())
    return ",".join(f"{el}:{amt[el] / tot:.4f}" for el in sorted(amt))


# ------------------------------------------------------------------ 1. file inventory
def s_inventory():
    rows = []
    roots = [os.path.join(BASE, "data")]
    extra = [d for d in glob.glob(os.path.join(BASE, "**"), recursive=True)
             if os.path.isdir(d) and re.search(r"raw|download|source|database|external", os.path.basename(d), re.I)
             and "/models/" not in d and "/.git" not in d]
    seen = set()
    for root in roots + extra:
        for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
            if p in seen or not os.path.isfile(p):
                continue
            seen.add(p)
            ext = os.path.splitext(p)[1].lower()
            if ext not in (".csv", ".parquet", ".json", ".jsonl", ".pkl", ".pt", ".db", ".zip", ".gz", ".xz", ".h5", ".npz", ".txt", ".xlsx"):
                continue
            if "/alignn_fidelity_graphs/" in p and ext != ".csv" or "/alignn_teacher_graphs/" in p and ext != ".csv":
                continue
            r = {"file": os.path.relpath(p, BASE), "size": human(os.path.getsize(p))}
            if ext == ".csv":
                try:
                    r["rows"] = f"{count_lines(p):,}"
                    hdr = pd.read_csv(p, nrows=0).columns.tolist()
                    r["columns"] = ", ".join(hdr)[:300]
                except Exception as e:
                    r["rows"] = f"error {type(e).__name__}"
            src = [n for k, n in NAME_PATTERNS if k in os.path.basename(p).lower()]
            r["source by name"] = src[0] if src else ""
            rows.append(r)
    w(f"{len(rows)} data files found.")
    w()
    tbl(sorted(rows, key=lambda r: r["file"]), ["file", "size", "rows", "source by name", "columns"])


# ------------------------------------------------------------------ 2. split families
def load(path, d, cols):
    use = [c for c in cols if c not in d["struct"]]
    df = pd.read_csv(path, usecols=use, low_memory=False)
    if d["struct"]:
        probe = d["struct"][0]
        s = pd.read_csv(path, usecols=[probe], low_memory=False)[probe]
        df["_has_structure"] = s.notna() & (s.astype(str).str.len() > 2)
    return df


FAMILIES = {}   # family -> split -> (path, df, det)


def s_splits():
    sp_dir = os.path.join(BASE, "data", "splits")
    cands = sorted(set(glob.glob(os.path.join(sp_dir, "*.csv")) + glob.glob(os.path.join(sp_dir, "*", "*.csv"))))
    for p in cands:
        name = os.path.splitext(os.path.basename(p))[0]
        m = re.match(r"(.*?)_?(train|val|valid|validation|test)$", name)
        fam, split = (m.group(1) or "plain", m.group(2)) if m else (name, "all")
        sub = os.path.relpath(os.path.dirname(p), sp_dir)
        if sub != ".":
            fam = f"{fam} [{sub}]"           # e.g. teacher [teacher] vs teacher [teacher_clean]
        split = {"valid": "val", "validation": "val"}.get(split, split)
        cols = pd.read_csv(p, nrows=0).columns.tolist()
        det = detect(cols)
        w(f"### {os.path.relpath(p, BASE)}  (family '{fam}', split '{split}')")
        w()
        w("Detected columns: " + ", ".join(f"{k}={v}" for k, v in det.items() if v))
        w()
        df = safe(load, p, det, cols)
        if df is None:
            continue
        FAMILIES.setdefault(fam, {})[split] = (p, df, det)
        n = len(df)
        line = [f"rows {n:,}"]
        if det["comp"]:
            line.append(f"unique composition ids {df[det['comp']].nunique():,}")
        if det["formula"]:
            line.append(f"unique formulas {df[det['formula']].nunique():,}")
        if "_has_structure" in df:
            line.append(f"rows with a structure {int(df['_has_structure'].sum()):,} ({df['_has_structure'].mean():.1%})")
        w(" · ".join(line))
        w()
        t = tiers(df[det["tier"]]) if det["tier"] else pd.Series(["(no tier column)"] * n)
        df["_tier"] = t.values
        y = pd.to_numeric(df[det["target"]], errors="coerce") if det["target"] else pd.Series(np.nan, index=df.index)
        rows = []
        for tn, g in df.groupby("_tier"):
            yy = y[g.index]
            rows.append({"tier": tn, "rows": f"{len(g):,}", "share": f"{len(g) / n:.1%}",
                         "unique comps": f"{g[det['comp']].nunique():,}" if det["comp"] else "",
                         "gap mean": f"{yy.mean():.3f}", "median": f"{yy.median():.3f}", "max": f"{yy.max():.2f}",
                         "= 0 eV": f"{(yy == 0).mean():.1%}", "> 15 eV": int((yy > 15).sum()), "missing": int(yy.isna().sum()),
                         "with structure": f"{int(g['_has_structure'].sum()):,}" if "_has_structure" in g else ""})
        w("**By tier**")
        w()
        tbl(rows, ["tier", "rows", "share", "unique comps", "gap mean", "median", "max", "= 0 eV", "> 15 eV", "missing", "with structure"])
        src, how = infer_source(df, cols)
        df["_source"] = src.values
        w(f"**By source** (from {how})")
        w()
        ct = pd.crosstab(df["_source"], df["_tier"], margins=True, margins_name="all")
        tbl([{"source": i, **{c: f"{int(v):,}" for c, v in r.items()}} for i, r in ct.iterrows()], ["source"] + list(ct.columns))
        if det["method"]:
            w(f"**By method** (column '{det['method']}')")
            w()
            ct = pd.crosstab(df[det["method"]].astype(str), df["_tier"], margins=True, margins_name="all")
            ct = ct.sort_values("all", ascending=False).head(40)
            tbl([{"method": i, **{c: f"{int(v):,}" for c, v in r.items()}} for i, r in ct.iterrows()], ["method"] + list(ct.columns))
        # any other low-cardinality text column may carry provenance: show it
        other = [c for c in cols if c not in det["struct"] and c not in (det["source"], det["method"], det["tier"])
                 and df[c].dtype == object and 1 < df[c].nunique() <= 30]
        for c in other:
            vc = df[c].astype(str).value_counts().head(15)
            w(f"Column '{c}' (possible provenance): " + "; ".join(f"{k} {v:,}" for k, v in vc.items()))
            w()
        if det["id"]:
            ex = df[det["id"]].astype(str).sample(min(8, n), random_state=0).tolist()
            w(f"Example ids from '{det['id']}': {ex}")
            w()


# ------------------------------------------------------------------ 3. overlaps
def keyset(df, det):
    if det["comp"]:
        return set(df[det["comp"]].astype(str)), "composition_group_id"
    if det["formula"]:
        return set(df[det["formula"]].map(norm_formula).dropna()), "normalised formula"
    return set(), "none"


def fkeys(df, det):
    return set(df[det["formula"]].map(norm_formula).dropna()) if det["formula"] else set()


def s_overlap():
    rows = []
    for fam, sp in FAMILIES.items():
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if a in sp and b in sp:
                ka, how = keyset(sp[a][1], sp[a][2])
                kb, _ = keyset(sp[b][1], sp[b][2])
                fa, fb = fkeys(sp[a][1], sp[a][2]), fkeys(sp[b][1], sp[b][2])
                rows.append({"family": fam, "pair": f"{a} ∩ {b}", "by": how, "shared": f"{len(ka & kb):,}",
                             f"share of {b}": f"{len(ka & kb) / max(1, len(kb)):.2%}",
                             "shared formulas (normalised)": f"{len(fa & fb):,}"})
    w("Within each family. 'shared' uses the composition id; 'shared formulas' uses the element fractions. "
      "If ids are disjoint but formulas overlap, the id is not one-per-formula (e.g. polymorph or rounding groups).")
    w()
    tbl(rows, ["family", "pair", "by", "shared", "share of val", "share of test", "shared formulas (normalised)"])
    rows = []
    fams = list(FAMILIES)
    for f1 in fams:
        for f2 in fams:
            if f1 == f2:
                continue
            for a in ("train",):
                for b in ("val", "test"):
                    if a in FAMILIES[f1] and b in FAMILIES[f2]:
                        k1 = fkeys(FAMILIES[f1][a][1], FAMILIES[f1][a][2])
                        k2 = fkeys(FAMILIES[f2][b][1], FAMILIES[f2][b][2])
                        if k1 and k2:
                            rows.append({"train of": f1, "vs": f"{f2} {b}", "shared formulas": f"{len(k1 & k2):,}",
                                         "share of the val/test set": f"{len(k1 & k2) / len(k2):.2%}"})
    w("Across families (e.g. teacher train vs student test = leakage check):")
    w()
    tbl(rows, ["train of", "vs", "shared formulas", "share of the val/test set"])
    # structure coverage of student rows via teacher compositions
    for fam in FAMILIES:
        if "teacher" in fam:
            continue
        for tf in [f for f in FAMILIES if "teacher" in f]:
            tk = set()
            for sp in FAMILIES[tf].values():
                tk |= fkeys(sp[1], sp[2])
            for split, (p, df, det) in FAMILIES[fam].items():
                if det["formula"] and tk:
                    has = df[det["formula"]].map(norm_formula).isin(tk)
                    w(f"- {fam} {split}: {int(has.sum()):,} of {len(df):,} rows ({has.mean():.1%}) have a composition present "
                      f"in the teacher files ({tf}) -> 'with structure'")
    w()


# ------------------------------------------------------------------ 4. teacher caches and packs
def s_teacher():
    for cache in ("alignn_fidelity_graphs", "alignn_teacher_graphs"):
        rows = []
        for split in ("train", "val", "test"):
            p = os.path.join(BASE, "data", cache, split, "index.csv")
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p)
            t = d["tier"] if "tier" in d else pd.Series([-9] * len(d))
            r = {"cache": cache, "split": split, "graphs": f"{len(d):,}",
                 "labelled T1": f"{int((t == 0).sum()):,}", "T2": f"{int((t == 1).sum()):,}", "T3": f"{int((t == 2).sum()):,}",
                 "unlabelled": f"{int((t < 0).sum()):,}",
                 "compositions": f"{d['composition_group_id'].nunique():,}" if "composition_group_id" in d else ""}
            info = os.path.join(BASE, "data", cache, split, "cache_info.json")
            if os.path.exists(info):
                ci = json.load(open(info))
                r["csv used"] = os.path.relpath(ci.get("csv", {}).get("path", ""), BASE) if isinstance(ci.get("csv"), dict) else ""
            rows.append(r)
        if rows:
            w(f"**Graph cache {cache}** (tier codes 0/1/2 = T1/T2/T3, -1 = structure without a band-gap label)")
            w()
            tbl(rows, ["cache", "split", "graphs", "labelled T1", "T2", "T3", "unlabelled", "compositions", "csv used"])
    packs = sorted(glob.glob(os.path.join(BASE, "models", "alignment", "teacher_embeddings*")))
    rows = []
    try:
        import torch
    except Exception:
        torch = None
        w("_torch not available: teacher packs listed by file only_")
    for d in packs:
        for split in ("train", "val", "test"):
            p = os.path.join(d, f"teacher_embeddings_{split}.pt")
            if not os.path.exists(p):
                continue
            r = {"pack": os.path.basename(d), "split": split, "size": human(os.path.getsize(p))}
            if torch is not None:
                try:
                    pk = torch.load(p, map_location="cpu", weights_only=False)
                    r["compositions"] = f"{len(pk.get('composition_ids', [])):,}"
                    z = pk.get("z_struct")
                    r["dim"] = z.shape[1] if z is not None else ""
                    r["keys"] = ", ".join(k for k in pk if k != "z_struct")[:120]
                    for k in ("n_structures", "structure_counts", "polymorph_mode", "meta"):
                        if k in pk and not hasattr(pk[k], "shape"):
                            r["keys"] += f" | {k}={str(pk[k])[:60]}"
                except Exception as e:
                    r["compositions"] = f"error {type(e).__name__}"
            rows.append(r)
    w("**Teacher embedding packs**")
    w()
    tbl(rows, ["pack", "split", "size", "compositions", "dim", "keys"])


# ------------------------------------------------------------------ 5. configs
def s_configs():
    pats = ["models/crabnet_student/*config*.json", "models/crabnet_student/*results*.json",
            "models/alignn_teacher_fidelity/run_config.json", "models/alignn_teacher_fidelity/metrics.json",
            "models/alignn_teacher*/*config*.json", "models/alignment/final_best_s42/results.json",
            "models/alignment/FINAL_CONFIG.txt"]
    keys = re.compile(r"d_model|n_heads|n_layers|ff_dim|dropout|max_elements|alignn_layers|gcn_layers|hidden_features|"
                      r"embedding_features|cutoff|max_neighbors|lr|learning_rate|batch|epochs|weight_decay|tier|aux|"
                      r"lambdas|select_on|seed|params|n_param|warm|head_mode|polymorph|train_unique|rows|samples", re.I)
    for pat in pats:
        for p in sorted(glob.glob(os.path.join(BASE, pat))):
            w(f"**{os.path.relpath(p, BASE)}**")
            w()
            if p.endswith(".txt"):
                w("```\n" + open(p).read()[:1500] + "\n```")
                w()
                continue
            try:
                j = json.load(open(p))
            except Exception as e:
                w(f"_unreadable: {e}_")
                continue
            flat = {}

            def walk(o, pre=""):
                if isinstance(o, dict):
                    for k, v in o.items():
                        walk(v, f"{pre}{k}.")
                elif not isinstance(o, list) or len(o) <= 6:
                    flat[pre[:-1]] = o
            walk(j)
            sel = {k: v for k, v in flat.items() if keys.search(k.split(".")[-1]) and "test" not in k and "val_" not in k}
            w("\n".join(f"- {k}: {v}" for k, v in list(sel.items())[:60]) or "_no matching keys_")
            w()
    for p in sorted(glob.glob(os.path.join(BASE, "models", "**", "*.pt"), recursive=True)):
        if re.search(r"crabnet_stageA_best|alignn_teacher_fidelity/best|final_best_s42/best", p):
            try:
                import torch
                ck = torch.load(p, map_location="cpu", weights_only=False)
                sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
                n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
                w(f"- parameters in {os.path.relpath(p, BASE)} (all tensors, incl. heads): {n:,}")
            except Exception as e:
                w(f"- {os.path.relpath(p, BASE)}: {type(e).__name__}")
    w()


# ------------------------------------------------------------------ 6. paper check
def s_paper():
    def get(fam_hint, split, tier=None, what="rows"):
        for fam, sp in FAMILIES.items():
            if fam_hint in fam and split in sp:
                df = sp[split][1]
                if tier:
                    df = df[df["_tier"] == tier]
                if what == "rows":
                    return len(df)
                if what == "struct" and "_has_structure" in df:
                    return int(df["_has_structure"].sum())
        return None
    claims = [
        ("Student train rows", 480387, get("student", "train")),
        ("Student train Tier 1", 451243, get("student", "train", "T1")),
        ("Student train Tier 2", 17487, get("student", "train", "T2")),
        ("Student train Tier 3", 11657, get("student", "train", "T3")),
        ("Student val Tier 2", 2214, get("student", "val", "T2")),
        ("Student val Tier 3", 1421, get("student", "val", "T3")),
        ("Student test rows", 59277, get("student", "test")),
        ("Student test Tier 1", 55840, get("student", "test", "T1")),
        ("Student test Tier 2", 2103, get("student", "test", "T2")),
        ("Student test Tier 3", 1334, get("student", "test", "T3")),
    ]
    for f, sp in FAMILIES.items():
        if "teacher" not in f:
            continue
        lab = lambda v, t=None: int((v[1]["_tier"].isin(["T1", "T2", "T3"]) if t is None else (v[1]["_tier"] == t)).sum())
        claims += [(f"{f}: labelled records, all splits (IEEE: 305,114)", 305114, sum(lab(v) for v in sp.values())),
                   (f"{f}: Tier-1 records (IEEE: 268,787)", 268787, sum(lab(v, "T1") for v in sp.values())),
                   (f"{f}: Tier-2 records (IEEE: 21,805)", 21805, sum(lab(v, "T2") for v in sp.values())),
                   (f"{f}: Tier-3 records (IEEE: 14,522)", 14522, sum(lab(v, "T3") for v in sp.values()))]
        if all("_has_structure" in v[1] for v in sp.values()):
            claims.append((f"{f}: rows with a structure, all splits", 268787, sum(int(v[1]["_has_structure"].sum()) for v in sp.values())))
    rows = []
    for name, paper, disk in claims:
        ok = "—" if disk is None else ("✓" if disk == paper else f"✗ (diff {disk - paper:+,})")
        rows.append({"quantity": name, "paper": f"{paper:,}", "on disk": "not found" if disk is None else f"{disk:,}", "match": ok})
    tbl(rows, ["quantity", "paper", "on disk", "match"])
    w("Also check by eye in section 2: test rows with a structure (paper 37,114), > 15 eV test rows (paper 39), "
      "and the source table (paper: Materials Project, JARVIS-DFT 3D/2D incl. halide perovskites, C2DB, SNUMAT "
      "+ composition-only records of an unnamed source).")
    w()


def main():
    if not os.path.isdir(BASE):
        sys.exit(f"{BASE} not found")
    w("# Dataset audit")
    w()
    w(f"Project `{BASE}` · {datetime.datetime.now():%Y-%m-%d %H:%M} · read-only scan by dataset_audit.py")
    w()
    for title, fn in [("1. Data files", s_inventory), ("2. Split files: tiers, sources, methods", s_splits),
                      ("3. Split integrity and overlaps", s_overlap), ("4. Teacher caches and embedding packs", s_teacher),
                      ("5. Saved model configurations", s_configs), ("6. Paper numbers vs disk", s_paper)]:
        w(f"## {title}")
        w()
        try:
            fn()
        except Exception as e:
            w(f"_section failed: {type(e).__name__}: {e}_")
            w()
    out = os.path.join(BASE, f"DATASET_AUDIT_{NOW}.md")
    with open(out, "x") as f:              # 'x' = create new, never overwrite
        f.write("\n".join(OUT) + "\n")
    print(f"\nreport written to {out}")


if __name__ == "__main__":
    main()
