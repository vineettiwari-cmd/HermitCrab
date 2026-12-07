#!/usr/bin/env python3
"""
FIDELITY-AWARE, MULTI-TASK ALIGNN TEACHER
=========================================

What is different from train_alignn_teacher.py (the September script)
---------------------------------------------------------------------
1. FIDELITY IS AN INPUT TO THE LOSS.  The old model returned one number per
   structure and the tier column was used only for reporting, so GGA, HSE06,
   TBmBJ ... labels of the same structure were averaged into one target.
   Here the network has THREE TIER HEADS and every row is trained only through
   the head of its own tier:
       --head_mode delta (default):  gap_T1 = f1(h)
                                     gap_T2 = f1(h) + d2(h)
                                     gap_T3 = f1(h) + d3(h)
       Tier 2/3 learn a CORRECTION on top of Tier 1, so the 451k Tier-1 rows
       train the shared part and the 11.6k Tier-3 rows only have to learn the
       shift. (--head_mode independent gives three separate heads.)
   The loss is tier-weighted (default 1:2:4, same as the CrabNet student) and
   normalised by the sum of weights.

2. AUXILIARY TARGETS THAT KEEP STRUCTURE IN THE EMBEDDING.  Trained on bandgap
   alone, the old teacher compressed structure away (Experiment A: crystal
   system 0.42 vs 0.40 for a composition-only model).  Auxiliary heads force the
   shared embedding to keep polymorph information:
     * structural labels computed from each structure with pymatgen
       (default: crystal_system, log_volume_per_atom, density,
       mean_coordination).  space group and log2_Z are deliberately NOT
       trained, so Experiment A still has held-out structural labels.
     * energy columns, if your teacher CSV has them per structure
       (formation energy, e_above_hull, ...; auto-detected, or --energy_aux).
   Each auxiliary loss is masked where the label is missing and standardised;
   total weight --aux_weight (default 0.3).

3. POLYMORPHS ARE KEPT.  Every structure is a separate graph during training.
   When exporting teacher packs for distillation, all polymorphs of a
   composition are embedded and combined (--polymorph_mode mean, default), or
   the lowest-energy / first structure is used.  Structures that appear in
   several rows (one per fidelity) are de-duplicated by a geometry hash first.

4. SAME GRAPHS AS BEFORE.  Graph construction is identical to the September
   script (k-nearest, cutoff 8.0, 12 neighbours, CGCNN 92-d atom features,
   line graph), but it is done ONCE and cached to disk in shards (with the
   structural labels), so 250 epochs do not rebuild 300k graphs every epoch.

Checks built in
---------------
  * composition leakage between teacher train and teacher/student val/test
  * every tier string maps to tier 1/2/3 (unknown tiers are reported, dropped)
  * 92-d atom features, finite graphs, finite targets
  * the cache is rebuilt automatically if the CSV or graph settings change
  * the backbone is the unmodified alignn ALIGNN class with fc -> Identity;
    the forward signature (g, lg) vs (g, lg, lattice) is detected at start-up
  * resumable: models/alignn_teacher_fidelity/last.pt is written every epoch

Stages
------
    python3 train_alignn_teacher_fidelity.py                 # cache + train + export
    python3 train_alignn_teacher_fidelity.py --stage cache   # only build graph cache
    python3 train_alignn_teacher_fidelity.py --stage train --resume
    python3 train_alignn_teacher_fidelity.py --stage export  # packs for step 2 / A / B

Outputs
-------
    data/alignn_fidelity_graphs/{train,val,test}/        graph cache + index.csv
    models/alignn_teacher_fidelity/best.pt, last.pt, history.csv, run_config.json,
        {val,test}_predictions.csv (all three tier heads + aux), metrics.json
    models/alignment/teacher_embeddings_alignn_fidelity/teacher_embeddings_{split}.pt
        (same format as step 1, plus teacher_pred_by_tier [N,3])
"""
import os
import re
import ast
import sys
import json
import math
import time
import glob
import random
import hashlib
import argparse
import platform
import multiprocessing as mp
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("DGLBACKEND", "pytorch")
import dgl  # noqa: E402
from jarvis.core.atoms import Atoms  # noqa: E402
from jarvis.core.graphs import Graph  # noqa: E402
from alignn.models.alignn import ALIGNN, ALIGNNConfig  # noqa: E402

# =============================================================================
# SETTINGS (paths are relative to --base_dir)
# =============================================================================
DEFAULT_BASE_DIR = os.path.expanduser("~/material_discovery_gnn")
TARGET_COLUMN = "bandgap_eV"
TIER_COLUMN = "tier"
FORMULA_COLUMN = "formula"
COMPOSITION_COLUMN = "composition_group_id"
STRUCT_COLS = ["elements", "positions", "cell", "pbc"]

# graph construction -- identical to train_alignn_teacher.py
GRAPH_CUTOFF = 8.0
MAX_NEIGHBORS = 12
ATOM_FEATURES = "cgcnn"
NEIGHBOR_STRATEGY = "k-nearest"
CACHE_VERSION = "alignn_fidelity_cache_v2"
SHARD_SIZE = int(os.environ.get("ALIGNN_CACHE_SHARD_SIZE", 2000))

ENERGY_CANDIDATES = ["formation_energy_per_atom", "formation_energy", "e_above_hull",
                     "energy_above_hull", "ehull", "energy_per_atom"]
CRYSTAL_SYSTEMS = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]
STRUCT_REG_LABELS = ["log_volume_per_atom", "density", "mean_coordination", "log2_Z"]
STRUCT_ALL_LABELS = ["crystal_system", "spacegroup"] + STRUCT_REG_LABELS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# small utilities
# =============================================================================
def log(msg=""):
    print(msg, flush=True)


def banner(msg):
    log("=" * 100)
    log(msg)
    log("=" * 100)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_value(value):
    if isinstance(value, (list, tuple, dict, np.ndarray)):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError("NaN structure field")
    text = str(value).strip()
    if not text:
        raise ValueError("empty structure field")
    try:
        return json.loads(text)
    except Exception:
        pass
    return ast.literal_eval(text)


def normalize_pbc(pbc):
    if isinstance(pbc, bool):
        return [pbc] * 3
    pbc = list(pbc)
    if len(pbc) != 3:
        raise ValueError(f"pbc must have 3 values, got {len(pbc)}")
    return [bool(x) for x in pbc]


def tier_index(value):
    """'TIER_1_LOW' / 'tier 2' / '3' / 3 -> 0/1/2 ; anything else -> None."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = str(value).strip().upper()
    m = re.search(r"TIER[\s_\-]*([123])", s) or re.fullmatch(r"([123])(\.0)?", s)
    return int(m.group(1)) - 1 if m else None


def find_teacher_csv(base_dir, split):
    name = f"teacher_{split}.csv"
    for c in (os.path.join(base_dir, "data", "splits", "teacher", name),
              os.path.join(base_dir, "data", "splits", name)):
        if os.path.exists(c):
            return c
    sys.exit(f"Cannot find {name} in data/splits/teacher/ or data/splits/ under {base_dir}")


def file_signature(path):
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime": int(st.st_mtime)}


def regression_metrics(p, y):
    p, y = np.asarray(p, np.float64), np.asarray(y, np.float64)
    if len(y) == 0:
        return {"n_samples": 0, "mae": float("nan"), "rmse": float("nan"), "bias": float("nan"),
                "r2": float("nan"), "pearson_r": float("nan")}
    e = p - y
    sst = float(np.sum((y - y.mean()) ** 2))
    return {"n_samples": int(len(y)), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "bias": float(np.mean(e)), "r2": float(1 - np.sum(e ** 2) / sst) if sst > 0 else float("nan"),
            "pearson_r": float(np.corrcoef(p, y)[0, 1]) if len(y) > 1 and p.std() > 0 and y.std() > 0
            else float("nan")}


# =============================================================================
# STAGE 1: graph cache with structural labels
# =============================================================================
def _worker_init():
    torch.set_num_threads(1)
    import warnings
    warnings.filterwarnings("ignore")


def graph_to_numpy(g):
    """DGL graph -> plain numpy dict. Workers return THIS, not DGL/torch objects: torch shares tensors
    between processes through file descriptors, which runs out on large datasets
    ('RuntimeError: received 0 items of ancdata')."""
    src, dst = g.edges()
    return {"n": int(g.num_nodes()), "src": src.numpy(), "dst": dst.numpy(),
            "ndata": {k: v.numpy() for k, v in g.ndata.items()},
            "edata": {k: v.numpy() for k, v in g.edata.items()}}


def numpy_to_graph(d):
    g = dgl.graph((torch.from_numpy(d["src"]), torch.from_numpy(d["dst"])), num_nodes=d["n"])
    for k, v in d["ndata"].items():
        g.ndata[k] = torch.from_numpy(v)
    for k, v in d["edata"].items():
        g.edata[k] = torch.from_numpy(v)
    return g


def build_one(job):
    """Worker: CSV row -> (row, graph, line graph, structural labels) or error."""
    row, elements, positions, cell, pbc = job
    import signal
    out = {"row": row, "ok": False}

    def _timeout(*_):
        raise TimeoutError("timeout")
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(120)
    try:
        els = list(parse_value(elements))
        pos = np.asarray(parse_value(positions), dtype=np.float64)
        lat = np.asarray(parse_value(cell), dtype=np.float64)
        pbc_ = normalize_pbc(parse_value(pbc))
        if pos.ndim != 2 or pos.shape[1] != 3 or lat.shape != (3, 3) or len(els) != len(pos) or len(els) == 0:
            raise ValueError("bad shapes")
        if not (np.isfinite(pos).all() and np.isfinite(lat).all()):
            raise ValueError("non-finite coordinates")
        atoms = Atoms(elements=els, coords=pos.tolist(), lattice_mat=lat.tolist(), cartesian=True, props=None)
        try:
            atoms.pbc = pbc_
        except Exception:
            pass
        g, lg = Graph.atom_dgl_multigraph(atoms=atoms, neighbor_strategy=NEIGHBOR_STRATEGY, cutoff=GRAPH_CUTOFF,
                                          max_neighbors=MAX_NEIGHBORS, atom_features=ATOM_FEATURES,
                                          compute_line_graph=True)
        if "atom_features" not in g.ndata or "r" not in g.edata or "h" not in lg.edata:
            raise RuntimeError("graph is missing atom_features / r / h")
        if g.ndata["atom_features"].shape[-1] != 92:
            raise RuntimeError(f"expected 92 atom features, got {g.ndata['atom_features'].shape[-1]}")
        if not (torch.isfinite(g.ndata["atom_features"]).all() and torch.isfinite(g.edata["r"]).all()
                and torch.isfinite(lg.edata["h"]).all()):
            raise RuntimeError("non-finite graph features")
        out["g"], out["lg"] = graph_to_numpy(g), graph_to_numpy(lg)
        out["struct_hash"] = hashlib.md5(
            (json.dumps(sorted(zip(els, np.round(pos, 3).tolist()))) +
             json.dumps(np.round(lat, 3).tolist())).encode()).hexdigest()
        out["n_atoms"] = len(els)
        out.update(structure_labels(els, pos, lat))
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {str(exc)[:150]}"
    finally:
        signal.alarm(0)
    return out


def structure_labels(els, pos, lat):
    """Structure-only descriptors (pymatgen). Failures give NaN, not a dropped row."""
    lab = {k: np.nan for k in STRUCT_ALL_LABELS}
    try:
        from pymatgen.core import Structure, Lattice, Element
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        s = Structure(Lattice(lat), els, pos, coords_are_cartesian=True)
        lab["log_volume_per_atom"] = float(np.log(s.volume / len(s)))
        lab["density"] = float(s.density)
        if len(s) <= 500:
            try:
                sga = SpacegroupAnalyzer(s, symprec=0.1, angle_tolerance=5)
                lab["crystal_system"] = CRYSTAL_SYSTEMS.index(sga.get_crystal_system())
                lab["spacegroup"] = int(sga.get_space_group_number())
                prim = sga.find_primitive() or s
                lab["log2_Z"] = float(np.log2(max(1, prim.composition.get_reduced_formula_and_factor()[1])))
            except Exception:
                pass
            radii = {}
            for sp in s.composition.elements:
                r = Element(str(sp)).atomic_radius
                radii[str(sp)] = float(r) if r is not None else 1.4
            idx = range(len(s)) if len(s) <= 120 else range(0, len(s), max(1, len(s) // 120))
            cns = []
            for i in idx:
                ri = radii[str(s[i].specie)]
                cns.append(sum(1 for n in s.get_neighbors(s[i], 4.5)
                               if n.nn_distance < 1.25 * (ri + radii[str(n.specie)])))
            lab["mean_coordination"] = float(np.mean(cns))
    except Exception:
        pass
    return lab


def build_cache(split, args, energy_cols):
    csv_path = find_teacher_csv(args.base_dir, split)
    cdir = os.path.join(args.base_dir, "data", "alignn_fidelity_graphs", split)
    info_path = os.path.join(cdir, "cache_info.json")
    want = {"version": CACHE_VERSION, "csv": file_signature(csv_path), "cutoff": GRAPH_CUTOFF,
            "max_neighbors": MAX_NEIGHBORS, "atom_features": ATOM_FEATURES, "strategy": NEIGHBOR_STRATEGY,
            "max_rows": args.max_rows, "seed": args.seed, "energy_cols": energy_cols,
            "shard_size": SHARD_SIZE}
    if os.path.exists(info_path):
        have = json.load(open(info_path))
        if {k: have.get(k) for k in want} == want and os.path.exists(os.path.join(cdir, "index.csv")):
            log(f"[cache:{split}] up to date ({have['n_ok']:,} graphs) -> {cdir}")
            return
        log(f"[cache:{split}] settings or CSV changed -> rebuilding")
    os.makedirs(cdir, exist_ok=True)
    for f in glob.glob(os.path.join(cdir, "graphs_*.bin")) + glob.glob(os.path.join(cdir, "index.csv")):
        os.remove(f)

    banner(f"BUILDING GRAPH CACHE: {split}  ({csv_path})")
    df = pd.read_csv(csv_path, low_memory=False)
    miss = [c for c in [TARGET_COLUMN, COMPOSITION_COLUMN] + STRUCT_COLS if c not in df.columns]
    if miss:
        sys.exit(f"{csv_path} is missing columns {miss}")
    df["_row"] = np.arange(len(df))                         # 0-based data row in the CSV
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    df["_tier"] = df[TIER_COLUMN].map(tier_index) if TIER_COLUMN in df else 0
    n0 = len(df)
    labelled = np.isfinite(df[TARGET_COLUMN])
    bad_tier = labelled & df["_tier"].isna()
    if bad_tier.any():
        log(f"[cache:{split}] WARNING {bad_tier.sum():,} LABELLED rows with unrecognised tier dropped: "
            f"{df.loc[bad_tier, TIER_COLUMN].astype(str).value_counts().head(5).to_dict()}")
    df = df[~bad_tier].dropna(subset=STRUCT_COLS + [COMPOSITION_COLUMN]).copy()
    # Unlabelled structures are KEPT: they still train the structural heads and, above all, they give
    # teacher embeddings for compositions that have structures but no bandgap label (old step-1 coverage).
    df.loc[~np.isfinite(df[TARGET_COLUMN]), "_tier"] = -1
    lab = df["_tier"] >= 0
    log(f"[cache:{split}] rows {n0:,} -> {len(df):,} usable structures | with bandgap label {lab.sum():,} "
        f"({100 * lab.mean():.1f}%), tiers {df.loc[lab, '_tier'].astype(int).add(1).value_counts().sort_index().to_dict()}"
        f" | without label {(~lab).sum():,} | compositions {df[COMPOSITION_COLUMN].nunique():,}")
    if args.max_rows and len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=args.seed)
        log(f"[cache:{split}] --max_rows: using {len(df):,} rows")
    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)   # shuffle once -> shards are mixed

    jobs = list(zip(df["_row"], df["elements"], df["positions"], df["cell"], df["pbc"]))
    meta = df[["_row", COMPOSITION_COLUMN, "_tier", TARGET_COLUMN] + energy_cols].copy()
    meta = meta.set_index("_row")
    for c in energy_cols:
        meta[c] = pd.to_numeric(meta[c], errors="coerce")

    t0 = time.time()
    index_rows, buf, shard, errors = [], [], 0, {}

    def flush():
        nonlocal buf, shard
        if not buf:
            return
        glist = []
        for r in buf:
            glist += [numpy_to_graph(r["g"]), numpy_to_graph(r["lg"])]
        dgl.save_graphs(os.path.join(cdir, f"graphs_{shard:05d}.bin"), glist)
        for local, r in enumerate(buf):
            m = meta.loc[r["row"]]
            rec = {"row": int(r["row"]), "composition_group_id": str(m[COMPOSITION_COLUMN]),
                   "tier": int(m["_tier"]), "target": float(m[TARGET_COLUMN]) if m["_tier"] >= 0 else float("nan"),
                   "shard": shard, "local": local,
                   "struct_hash": r["struct_hash"], "n_atoms": r["n_atoms"]}
            rec.update({k: r[k] for k in STRUCT_ALL_LABELS})
            rec.update({c: float(m[c]) for c in energy_cols})
            index_rows.append(rec)
        shard += 1
        buf = []

    with mp.get_context("fork").Pool(args.workers, initializer=_worker_init) as pool:
        for k, r in enumerate(pool.imap(build_one, jobs, chunksize=16), 1):
            if r["ok"]:
                buf.append(r)
                if len(buf) >= SHARD_SIZE:
                    flush()
            else:
                key = r["error"].split(":")[0]
                errors[key] = errors.get(key, 0) + 1
            if k % 5000 == 0 or k == len(jobs):
                el = time.time() - t0
                log(f"   {k:,}/{len(jobs):,} structures | {el / 60:.1f} min | ETA "
                    f"{el / k * (len(jobs) - k) / 60:.1f} min | failed {sum(errors.values()):,}")
    flush()
    idx = pd.DataFrame(index_rows)
    idx.to_csv(os.path.join(cdir, "index.csv"), index=False)
    want.update({"n_rows_in": int(len(df)), "n_ok": int(len(idx)), "n_failed": int(sum(errors.values())),
                 "failures": errors, "n_shards": shard,
                 "struct_label_coverage": {k: float(idx[k].notna().mean()) for k in STRUCT_ALL_LABELS}})
    json.dump(want, open(info_path, "w"), indent=2)
    log(f"[cache:{split}] {len(idx):,} graphs in {shard} shards, {sum(errors.values()):,} failed {errors} | "
        f"label coverage { {k: round(v, 3) for k, v in want['struct_label_coverage'].items()} }")
    if len(idx) < 0.95 * len(df):
        log(f"[cache:{split}] WARNING: more than 5 % of structures failed -- check the failure reasons above")


# =============================================================================
# data streaming from the cache
# =============================================================================
class ShardData:
    """Labels for one split + on-demand loading of graph shards."""

    def __init__(self, split, base_dir, task):
        self.split = split
        self.dir = os.path.join(base_dir, "data", "alignn_fidelity_graphs", split)
        self.idx = pd.read_csv(os.path.join(self.dir, "index.csv"))
        self.idx["composition_group_id"] = self.idx["composition_group_id"].astype(str)
        self.idx = self.idx.sort_values(["shard", "local"]).reset_index(drop=True)
        self.n = len(self.idx)
        self.target = torch.tensor(self.idx["target"].values, dtype=torch.float32)
        self.tier = torch.tensor(self.idx["tier"].values, dtype=torch.long)       # -1 = no bandgap label
        self.labelled = self.idx["tier"].values >= 0
        self.n_labelled = int(self.labelled.sum())
        self.reg = {}
        for name in task["reg_aux"]:
            v = self.idx[name].values.astype(np.float64)
            mu, sd = task["reg_stats"][name]
            self.reg[name] = torch.tensor((v - mu) / sd, dtype=torch.float32)      # NaN = missing
        cs = self.idx["crystal_system"].values if "crystal_system" in self.idx else np.full(self.n, np.nan)
        self.cs = torch.tensor(np.where(np.isnan(cs), -1, cs).astype(np.int64))
        self.shard_rows = {s: np.where(self.idx["shard"].values == s)[0] for s in self.idx["shard"].unique()}
        self._cache = {}

    def load_shard(self, s):
        if s not in self._cache:
            gl, _ = dgl.load_graphs(os.path.join(self.dir, f"graphs_{int(s):05d}.bin"))
            self._cache[s] = (gl[0::2], gl[1::2])
        return self._cache[s]

    def drop(self, keep):
        for s in list(self._cache):
            if s not in keep:
                del self._cache[s]

    def batches(self, batch_size, shuffle, pool_shards=6, rng=None, unlabelled_frac=1.0, labelled_only=False):
        shards = list(self.shard_rows)
        if shuffle:
            rng.shuffle(shards)
        for p in range(0, len(shards), pool_shards):
            pool = shards[p:p + pool_shards]
            self.drop(set(pool))
            rows = np.concatenate([self.shard_rows[s] for s in pool])
            if labelled_only:
                rows = rows[self.labelled[rows]]
            elif unlabelled_frac < 1.0:
                keep = self.labelled[rows] | (rng.random(len(rows)) < unlabelled_frac)
                rows = rows[keep]
            if len(rows) == 0:
                continue
            if shuffle:
                rng.shuffle(rows)
            for b in range(0, len(rows), batch_size):
                yield self.make_batch(rows[b:b + batch_size])
        self.drop(set())

    def make_batch(self, rows):
        gs, lgs = [], []
        sh, lo = self.idx["shard"].values, self.idx["local"].values
        for r in rows:
            g, lg = self.load_shard(sh[r])
            gs.append(g[lo[r]])
            lgs.append(lg[lo[r]])
        rows_t = torch.as_tensor(rows)
        return {"g": dgl.batch(gs), "lg": dgl.batch(lgs), "rows": rows_t, "target": self.target[rows_t],
                "tier": self.tier[rows_t], "cs": self.cs[rows_t],
                "reg": {k: v[rows_t] for k, v in self.reg.items()}}


# =============================================================================
# model
# =============================================================================
def mlp(d_in, d_out, hidden=128):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), nn.Linear(hidden, d_out))


class FidelityALIGNN(nn.Module):
    def __init__(self, alignn_cfg, head_mode, reg_aux, use_cs):
        super().__init__()
        self.backbone = ALIGNN(config=alignn_cfg)
        self.backbone.fc = nn.Identity()                 # backbone now returns the pooled embedding h
        d = alignn_cfg.hidden_features
        self.d = d
        self.head_mode = head_mode
        self.tier_heads = nn.ModuleList([mlp(d, 1) for _ in range(3)])
        self.reg_heads = nn.ModuleDict({k: mlp(d, 1) for k in reg_aux})
        self.cs_head = mlp(d, len(CRYSTAL_SYSTEMS)) if use_cs else None
        self.call_mode = None                            # "g_lg" or "g_lg_lat", detected on first call

    def embed(self, g, lg):
        if self.call_mode is None:
            try:
                h = self.backbone((g, lg))
                self.call_mode = "g_lg"
            except (ValueError, TypeError):
                lat = torch.zeros(g.batch_size, 3, 3, device=g.device)
                h = self.backbone((g, lg, lat))
                self.call_mode = "g_lg_lat"
            log(f"[model] ALIGNN forward signature: {self.call_mode}")
        elif self.call_mode == "g_lg":
            h = self.backbone((g, lg))
        else:
            h = self.backbone((g, lg, torch.zeros(g.batch_size, 3, 3, device=g.device)))
        if h.dim() == 1:                                  # ALIGNN squeezes a batch of one
            h = h.unsqueeze(0)
        if h.shape[-1] != self.d:
            raise RuntimeError(f"pooled embedding has dim {h.shape[-1]}, expected {self.d}")
        return h

    def tier_outputs(self, h):
        o = [head(h).squeeze(-1) for head in self.tier_heads]
        if self.head_mode == "delta":
            return torch.stack([o[0], o[0] + o[1], o[0] + o[2]], 1)
        return torch.stack(o, 1)

    def forward(self, g, lg):
        h = self.embed(g, lg)
        out = {"h": h, "tiers": self.tier_outputs(h),
               "reg": {k: m(h).squeeze(-1) for k, m in self.reg_heads.items()}}
        if self.cs_head is not None:
            out["cs"] = self.cs_head(h)
        return out


def compute_loss(out, batch, task, args):
    lab = batch["tier"] >= 0                                       # rows with a bandgap label
    tier = batch["tier"].clamp_min(0)
    head = torch.zeros_like(tier) if args.tier_blind else tier     # --tier_blind = old behaviour (ablation)
    pred = out["tiers"].gather(1, head.unsqueeze(1)).squeeze(1)
    if lab.any():
        w = (torch.ones_like(pred) if args.tier_blind
             else torch.tensor(args.tier_weights, device=pred.device)[tier])
        per = F.smooth_l1_loss(pred[lab], batch["target"][lab], beta=args.huber_beta, reduction="none")
        l_bg = (per * w[lab]).sum() / w[lab].sum()
    else:
        l_bg = torch.zeros((), device=pred.device)
    aux_terms = {}
    for k, p in out["reg"].items():
        y = batch["reg"][k]
        m = torch.isfinite(y)
        if m.any():
            aux_terms[k] = F.smooth_l1_loss(p[m], y[m], beta=1.0)
    if "cs" in out:
        m = batch["cs"] >= 0
        if m.any():
            aux_terms["crystal_system"] = F.cross_entropy(out["cs"][m], batch["cs"][m])
    n_aux = len(task["reg_aux"]) + int(task["use_cs"])
    l_aux = sum(aux_terms.values()) / max(1, n_aux) if aux_terms else torch.zeros((), device=pred.device)
    return l_bg + args.aux_weight * l_aux, l_bg, aux_terms


def to_device(batch):
    b = dict(batch)
    b["g"], b["lg"] = batch["g"].to(DEVICE), batch["lg"].to(DEVICE)
    for k in ("target", "tier", "cs"):
        b[k] = batch[k].to(DEVICE)
    b["reg"] = {k: v.to(DEVICE) for k, v in batch["reg"].items()}
    return b


@torch.no_grad()
def evaluate(model, data, task, args, return_df=False):
    model.eval()
    P3, CS, REG, ROWS, H = [], [], {k: [] for k in task["reg_aux"]}, [], []
    for batch in data.batches(args.eval_batch_size, shuffle=False, labelled_only=True):
        b = to_device(batch)
        out = model(b["g"], b["lg"])
        P3.append(out["tiers"].float().cpu())
        ROWS.append(batch["rows"])
        if "cs" in out:
            CS.append(out["cs"].argmax(1).cpu())
        for k in REG:
            REG[k].append(out["reg"][k].float().cpu())
    rows = torch.cat(ROWS).numpy()
    p3 = torch.cat(P3).numpy()
    y, t = data.target.numpy()[rows], data.tier.numpy()[rows]
    sel = p3[np.arange(len(rows)), np.zeros_like(t) if args.tier_blind else np.clip(t, 0, 2)]
    L = t >= 0
    res = {"all": regression_metrics(sel[L], y[L]),
           "per_tier": {f"TIER_{k + 1}": regression_metrics(sel[t == k], y[t == k]) for k in range(3)}}
    maes = [v["mae"] for v in res["per_tier"].values() if v["n_samples"] > 0]
    res["macro_tier_mae"] = float(np.mean(maes))
    res["aux"] = {}
    if CS:
        cs_true = data.cs.numpy()[rows]
        cs_pred = torch.cat(CS).numpy()
        m = cs_true >= 0
        res["aux"]["crystal_system_acc"] = float((cs_pred[m] == cs_true[m]).mean()) if m.any() else float("nan")
    for k in REG:
        pz = torch.cat(REG[k]).numpy()
        yz = data.reg[k].numpy()[rows]
        m = np.isfinite(yz)
        res["aux"][f"{k}_r2"] = regression_metrics(pz[m], yz[m])["r2"] if m.sum() > 1 else float("nan")
    if return_df:
        idx = data.idx.iloc[rows]
        df = pd.DataFrame({"row": idx["row"].values, "composition_group_id": idx["composition_group_id"].values,
                           "tier": [f"TIER_{k + 1}" if k >= 0 else "UNLABELLED" for k in t], "target_bandgap_eV": y,
                           "predicted_bandgap_eV": sel, "absolute_error_eV": np.abs(sel - y),
                           "pred_tier1_eV": p3[:, 0], "pred_tier2_eV": p3[:, 1], "pred_tier3_eV": p3[:, 2]})
        for k in REG:
            mu, sd = task["reg_stats"][k]
            df[f"pred_{k}"] = torch.cat(REG[k]).numpy() * sd + mu
        if CS:
            df["pred_crystal_system"] = [CRYSTAL_SYSTEMS[i] for i in torch.cat(CS).numpy()]
        return res, df
    return res


def print_eval(title, res):
    a = res["all"]
    log(f"{title}: MAE {a['mae']:.4f} eV | RMSE {a['rmse']:.4f} | R2 {a['r2']:.4f} | "
        f"macro-tier MAE {res['macro_tier_mae']:.4f}")
    for k, v in res["per_tier"].items():
        if v["n_samples"]:
            log(f"    {k}: N={v['n_samples']:,}  MAE={v['mae']:.4f}  bias={v['bias']:+.4f}  R2={v['r2']:.4f}")
    if res["aux"]:
        log("    aux: " + "  ".join(f"{k}={v:.3f}" for k, v in res["aux"].items()))


# =============================================================================
# checks
# =============================================================================
def leakage_check(args):
    comps = {}
    for sp in ("train", "val", "test"):
        comps[sp] = set(pd.read_csv(os.path.join(args.base_dir, "data", "alignn_fidelity_graphs", sp, "index.csv"),
                                    usecols=["composition_group_id"])["composition_group_id"].astype(str))
    problems = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        n = len(comps[a] & comps[b])
        if n:
            problems.append(f"teacher {a} & teacher {b}: {n} shared compositions")
    for sp in ("val", "test"):
        p = os.path.join(args.base_dir, "data", "splits", f"student_{sp}.csv")
        if os.path.exists(p):
            s = set(pd.read_csv(p, usecols=[COMPOSITION_COLUMN])[COMPOSITION_COLUMN].astype(str))
            n = len(comps["train"] & s)
            if n:
                problems.append(f"teacher train & student {sp}: {n} shared compositions")
    if problems:
        msg = "LEAKAGE CHECK FAILED:\n  " + "\n  ".join(problems)
        if args.allow_overlap:
            log(msg + "\n  (continuing because --allow_overlap was given)")
        else:
            sys.exit(msg + "\nFix the splits, or pass --allow_overlap if this is intended.")
    else:
        log("[check] no composition overlap between teacher train and teacher/student val/test")


def detect_energy_cols(args):
    if args.energy_aux == ["none"]:
        return []
    head = pd.read_csv(find_teacher_csv(args.base_dir, "train"), nrows=20000, low_memory=False)
    cands = ENERGY_CANDIDATES if args.energy_aux == ["auto"] else args.energy_aux
    found = []
    for c in cands:
        if c in head.columns and pd.to_numeric(head[c], errors="coerce").notna().mean() > 0.01:
            found.append(c)
        elif args.energy_aux != ["auto"]:
            sys.exit(f"--energy_aux column '{c}' missing or empty in the teacher CSV")
    log(f"[aux] energy columns used as auxiliary targets: {found or 'none found in teacher CSV'}")
    return found


# =============================================================================
# STAGE 2: training
# =============================================================================
def make_task(args, energy_cols):
    tr = pd.read_csv(os.path.join(args.base_dir, "data", "alignn_fidelity_graphs", "train", "index.csv"))
    reg_aux = [k for k in args.struct_aux if k in STRUCT_REG_LABELS] + energy_cols
    stats = {}
    for k in reg_aux:
        v = tr[k].astype(float)
        if v.notna().mean() < 0.05:
            log(f"[aux] '{k}' available for only {100 * v.notna().mean():.1f}% of train rows -> skipped")
            continue
        stats[k] = (float(v.mean()), float(v.std()) or 1.0)
    use_cs = "crystal_system" in args.struct_aux and tr["crystal_system"].notna().mean() >= 0.05
    task = {"reg_aux": list(stats), "reg_stats": stats, "use_cs": bool(use_cs), "energy_cols": energy_cols}
    held = [k for k in ["spacegroup", "log2_Z"] + STRUCT_REG_LABELS + ["crystal_system"]
            if k not in task["reg_aux"] and not (k == "crystal_system" and use_cs)]
    log(f"[aux] trained: {task['reg_aux'] + (['crystal_system'] if use_cs else [])} | "
        f"held out for Experiment A: {held}")
    return task


def build_model(args, task):
    cfg = ALIGNNConfig(name="alignn", alignn_layers=args.alignn_layers, gcn_layers=args.gcn_layers,
                       atom_input_features=92, edge_input_features=80, triplet_input_features=40,
                       embedding_features=64, hidden_features=args.hidden_features, output_features=1,
                       link="identity", zero_inflated=False, classification=False, num_classes=2,
                       extra_features=0)
    return FidelityALIGNN(cfg, args.head_mode, task["reg_aux"], task["use_cs"]).to(DEVICE), cfg


def warm_start(model, cfg, path):
    """Copy the ALIGNN layers of an already-trained teacher (e.g. your September
    alignn_teacher_bandgap_best.pt) into the backbone. Only the new heads start
    from scratch, so far fewer epochs are needed."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    old_cfg = ck.get("config") or ck.get("alignn_config") or {}
    for k in ("alignn_layers", "gcn_layers", "hidden_features", "embedding_features", "atom_input_features"):
        if k in old_cfg and old_cfg[k] != getattr(cfg, k):
            sys.exit(f"--init_from: checkpoint has {k}={old_cfg[k]} but this run uses {getattr(cfg, k)}")
    sd = ck.get("model_state_dict", ck)
    if any(k.startswith("backbone.") for k in sd):          # a checkpoint of this script
        sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}  # old single-output layer is not used
    missing, unexpected = model.backbone.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("fc.")]
    if missing or unexpected:
        sys.exit(f"--init_from: weights do not match the ALIGNN backbone.\n  missing: {missing[:10]}\n"
                 f"  unexpected: {unexpected[:10]}")
    log(f"[warm start] loaded {len(sd)} backbone tensors from {path} (epoch {ck.get('epoch', '?')}); "
        f"heads start fresh")


def train(args, energy_cols):
    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)
    task = make_task(args, energy_cols)
    data = {sp: ShardData(sp, args.base_dir, task) for sp in ("train", "val", "test")}
    for sp, d in data.items():
        tc = pd.Series(d.tier.numpy()[d.labelled] + 1).value_counts().sort_index().to_dict()
        log(f"[data] {sp}: {d.n:,} structures | labelled {d.n_labelled:,} (tiers {tc}) | unlabelled "
            f"{d.n - d.n_labelled:,} | compositions {d.idx['composition_group_id'].nunique():,}")
    if data["train"].n_labelled == 0:
        sys.exit("no labelled training rows")
    if data["train"].tier[data["train"].labelled].unique().numel() < 2:
        log("[WARN] the teacher training data contains a single tier -- the tier heads cannot learn fidelity.")

    model, cfg = build_model(args, task)
    if args.init_from and not (args.resume and os.path.exists(os.path.join(model_dir, "last.pt"))):
        warm_start(model, cfg, args.init_from)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if args.tier_blind:
        log("[model] ABLATION --tier_blind: every row trains the Tier-1 head, no tier weights (old behaviour)")
    log(f"[model] trainable parameters: {n_par:,} | head mode: {args.head_mode} | "
        f"tier weights {args.tier_weights} | aux weight {args.aux_weight}")

    # init Tier-1 head bias at the train mean (faster start; deltas start at ~0)
    with torch.no_grad():
        ylab = data["train"].target[torch.as_tensor(data["train"].labelled)]
        model.tier_heads[0][-1].bias.fill_(float(ylab.mean()))
        if args.head_mode == "delta":
            for k in (1, 2):
                m = data["train"].tier == k
                if m.any():
                    model.tier_heads[k][-1].bias.fill_(float(data["train"].target[m].mean() - ylab.mean()))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=args.lr_patience,
                                                       min_lr=1e-7)
    run_config = {k: v for k, v in vars(args).items()}
    run_config.update({"task": task, "alignn_config": cfg.model_dump() if hasattr(cfg, "model_dump") else cfg.dict(),
                       "graph": {"cutoff": GRAPH_CUTOFF, "max_neighbors": MAX_NEIGHBORS,
                                 "atom_features": ATOM_FEATURES, "strategy": NEIGHBOR_STRATEGY},
                       "environment": {"python": sys.version, "torch": torch.__version__, "dgl": dgl.__version__,
                                       "platform": platform.platform(), "device": str(DEVICE),
                                       "time": datetime.now().isoformat()},
                       "sizes": {sp: d.n for sp, d in data.items()}})
    json.dump(run_config, open(os.path.join(model_dir, "run_config.json"), "w"), indent=2, default=str)

    start, best, best_epoch, bad, history = 1, float("inf"), 0, 0, []
    last_path, best_path = os.path.join(model_dir, "last.pt"), os.path.join(model_dir, "best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        start, best, best_epoch, bad = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["bad"]
        history = ck["history"]
        log(f"[resume] from epoch {ck['epoch']} (best {best:.4f} at epoch {best_epoch})")

    rng = np.random.default_rng(args.seed)
    for epoch in range(start, args.epochs + 1):
        model.train()
        t0, n_seen, sums = time.time(), 0, {"loss": 0.0, "bg": 0.0}
        aux_sums = {}
        d_tr = data["train"]
        n_rows = d_tr.n_labelled + args.unlabelled_frac * (d_tr.n - d_tr.n_labelled)
        n_batches = math.ceil(n_rows / args.batch_size)
        for bi, batch in enumerate(d_tr.batches(args.batch_size, True, args.pool_shards, rng,
                                                unlabelled_frac=args.unlabelled_frac), 1):
            b = to_device(batch)
            out = model(b["g"], b["lg"])
            loss, l_bg, aux = compute_loss(out, b, task, args)
            if not torch.isfinite(loss):
                sys.exit(f"non-finite loss at epoch {epoch} batch {bi}; aux terms {aux}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            n = len(batch["rows"])
            n_seen += n
            sums["loss"] += loss.item() * n
            sums["bg"] += l_bg.item() * n
            for k, v in aux.items():
                aux_sums[k] = aux_sums.get(k, 0.0) + v.item() * n
            if bi % args.log_every == 0:
                el = time.time() - t0
                log(f"  epoch {epoch} batch {bi:6d}/{n_batches} | loss {loss.item():.4f} | gradnorm {float(gn):.2f}"
                    f" | {el / 60:.1f} min | ETA {el / bi * (n_batches - bi) / 60:.1f} min")
        val = evaluate(model, data["val"], task, args)
        score = val["macro_tier_mae"]
        sched.step(score)
        lr = opt.param_groups[0]["lr"]
        log(f"EPOCH {epoch} | train loss {sums['loss'] / n_seen:.4f} (bandgap {sums['bg'] / n_seen:.4f}"
            + "".join(f", {k} {v / n_seen:.3f}" for k, v in aux_sums.items())
            + f") | lr {lr:.2e} | {(time.time() - t0) / 60:.1f} min")
        print_eval("  VAL", val)
        rec = {"epoch": epoch, "lr": lr, "train_loss": sums["loss"] / n_seen, "train_bandgap_loss": sums["bg"] / n_seen,
               "val_mae": val["all"]["mae"], "val_macro_tier_mae": score,
               **{f"val_{k}_mae": v["mae"] for k, v in val["per_tier"].items()},
               **{f"val_{k}_bias": v["bias"] for k, v in val["per_tier"].items()},
               **{f"val_aux_{k}": v for k, v in val["aux"].items()},
               **{f"train_aux_{k}": v / n_seen for k, v in aux_sums.items()}}
        history.append(rec)
        pd.DataFrame(history).to_csv(os.path.join(model_dir, "history.csv"), index=False)
        if score < best - 1e-5:
            best, best_epoch, bad = score, epoch, 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "run_config": run_config,
                        "task": task, "alignn_config": run_config["alignn_config"], "head_mode": args.head_mode,
                        "val": val, "best_val_macro_tier_mae": best, "call_mode": model.call_mode}, best_path)
            log(f"  NEW BEST (macro-tier val MAE {best:.4f}) -> {best_path}")
        else:
            bad += 1
            log(f"  no improvement {bad}/{args.patience} (best {best:.4f} at epoch {best_epoch})")
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(),
                    "scheduler_state_dict": sched.state_dict(), "best": best, "best_epoch": best_epoch, "bad": bad,
                    "history": history}, last_path)
        if bad >= args.patience:
            log("EARLY STOPPING")
            break

    banner("FINAL EVALUATION (best checkpoint)")
    ck = torch.load(best_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    metrics = {"best_epoch": ck["epoch"]}
    for sp in ("val", "test"):
        res, df = evaluate(model, data[sp], task, args, return_df=True)
        print_eval(f"{sp.upper()} (epoch {ck['epoch']})", res)
        df.to_csv(os.path.join(model_dir, f"{sp}_predictions.csv"), index=False)
        metrics[sp] = res
    json.dump(metrics, open(os.path.join(model_dir, "metrics.json"), "w"), indent=2)
    log(f"saved: {model_dir}/best.pt, history.csv, metrics.json, val/test_predictions.csv")


# =============================================================================
# STAGE 3: export teacher packs for step 2 and Experiments A/B
# =============================================================================
@torch.no_grad()
def export(args, energy_cols):
    model_dir = args.model_dir
    ck = torch.load(os.path.join(model_dir, "best.pt"), map_location=DEVICE, weights_only=False)
    task = ck["task"]
    tier_blind = bool(ck.get("run_config", {}).get("tier_blind", False))
    cfg = ALIGNNConfig(**ck["alignn_config"])
    model = FidelityALIGNN(cfg, ck["head_mode"], task["reg_aux"], task["use_cs"]).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    out_dir = os.path.join(args.base_dir, "models", "alignment", args.pack_dir_name)
    os.makedirs(out_dir, exist_ok=True)
    energy_rank = next((c for c in ("e_above_hull", "energy_above_hull", "ehull", "formation_energy_per_atom",
                                    "formation_energy") if c in task["energy_cols"]), None)
    banner(f"EXPORT TEACHER PACKS (polymorph mode: {args.polymorph_mode}; energy for ranking: "
           f"{energy_rank or 'none'}) -> {out_dir}")
    for sp in ("train", "val", "test"):
        data = ShardData(sp, args.base_dir, task)
        Z, P3, ROWS = [], [], []
        for batch in data.batches(args.eval_batch_size, shuffle=False):
            b = to_device(batch)
            o = model(b["g"], b["lg"])
            Z.append(o["h"].float().cpu())
            P3.append(o["tiers"].float().cpu())
            ROWS.append(batch["rows"])
        rows = torch.cat(ROWS).numpy()
        Z, P3 = torch.cat(Z), torch.cat(P3)
        idx = data.idx.iloc[rows].reset_index(drop=True)
        idx["_k"] = np.arange(len(idx))
        uniq = idx.sort_values("row").drop_duplicates(["composition_group_id", "struct_hash"])  # one per polymorph
        if energy_rank:
            uniq = uniq.assign(_e=uniq[energy_rank].fillna(np.inf))
        comp_ids, z_out, p_out, n_struct, rep_rows = [], [], [], [], []
        for cid, grp in uniq.groupby("composition_group_id", sort=True):
            k = grp["_k"].values
            if energy_rank:
                rep = grp.sort_values(["_e", "row"]).iloc[0]
            else:
                rep = grp.sort_values("row").iloc[0]
            if args.polymorph_mode == "mean":
                z, p = Z[k].mean(0), P3[k].mean(0)
            else:                                           # lowest_energy (falls back to first) or first
                z, p = Z[int(rep["_k"])], P3[int(rep["_k"])]
            comp_ids.append(str(cid))
            z_out.append(z)
            p_out.append(p)
            n_struct.append(len(k))
            rep_rows.append(int(rep["row"]))
        p_out = torch.stack(p_out)
        pack = {"split": sp, "composition_ids": comp_ids, "z_struct": torch.stack(z_out),
                "teacher_pred": p_out[:, 0].clone(), "teacher_pred_by_tier": p_out,
                "n_structures": torch.tensor(n_struct), "selected_global_index": torch.tensor(rep_rows),
                "energy_column_used": energy_rank, "polymorph_mode": args.polymorph_mode,
                "teacher_checkpoint": os.path.join(model_dir, "best.pt"), "teacher_epoch": ck["epoch"],
                "graph_cache_format": CACHE_VERSION, "teacher_type": "alignn_fidelity_multitask"}
        if tier_blind:
            # a tier-blind teacher only trained its Tier-1 head: its Tier-2/3 outputs are untrained, so they
            # must not be offered as targets. Without teacher_pred_by_tier, step 2 falls back to the old
            # behaviour (L_pred on Tier-1 rows only), which is the fair ablation.
            del pack["teacher_pred_by_tier"]
            pack["teacher_type"] = "alignn_tier_blind_multitask"
        torch.save(pack, os.path.join(out_dir, f"teacher_embeddings_{sp}.pt"))
        torch.save({"rows": torch.tensor(idx["row"].values), "composition_ids": idx["composition_group_id"].tolist(),
                    "struct_hash": idx["struct_hash"].tolist(), "z": Z, "pred_by_tier": P3},
                   os.path.join(out_dir, f"structure_level_{sp}.pt"))
        log(f"[{sp}] {len(comp_ids):,} compositions from {len(uniq):,} unique structures "
            f"({len(idx):,} rows) | z dim {Z.shape[1]} | mean structures/composition {np.mean(n_struct):.2f}")
    log(f"\nUse these packs with:  export TEACHER_EMB_DIR={out_dir}")


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "cache", "train", "export"], default="all")
    ap.add_argument("--base_dir", default=DEFAULT_BASE_DIR)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--max_rows", type=int, default=0, help="debug: use only N rows per split (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    # model / training (defaults = your September teacher)
    ap.add_argument("--alignn_layers", type=int, default=4)
    ap.add_argument("--gcn_layers", type=int, default=4)
    ap.add_argument("--hidden_features", type=int, default=256)
    ap.add_argument("--head_mode", choices=["delta", "independent"], default="delta")
    ap.add_argument("--tier_weights", type=float, nargs=3, default=[1.0, 2.0, 4.0])
    ap.add_argument("--aux_weight", type=float, default=0.3)
    ap.add_argument("--struct_aux", nargs="*",
                    default=["crystal_system", "log_volume_per_atom", "density", "mean_coordination"],
                    help=f"structural auxiliary targets; choose from {STRUCT_ALL_LABELS[:1] + STRUCT_REG_LABELS}")
    ap.add_argument("--energy_aux", nargs="*", default=["auto"],
                    help="energy columns of the teacher CSV used as aux targets: auto | none | explicit names")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--lr_patience", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--huber_beta", type=float, default=1.0)
    ap.add_argument("--pool_shards", type=int, default=6, help="shards mixed together when shuffling")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--run_name", default="", help="suffix for the model folder, e.g. tier_blind for the ablation")
    ap.add_argument("--unlabelled_frac", type=float, default=0.25,
                    help="fraction of structures WITHOUT a bandgap label mixed into each training epoch "
                         "(they train only the structural heads; 0 = labelled structures only)")
    ap.add_argument("--init_from", default="",
                    help="warm start the ALIGNN layers from a trained teacher checkpoint, e.g. "
                         "models/alignn_teacher/alignn_teacher_bandgap_best.pt (cuts training time a lot)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tier_blind", action="store_true",
                    help="ABLATION: reproduce the old teacher (one output for every tier, unweighted loss)")
    ap.add_argument("--allow_overlap", action="store_true")
    # export
    ap.add_argument("--polymorph_mode", choices=["mean", "lowest_energy", "first"], default="mean")
    ap.add_argument("--pack_dir_name", default="teacher_embeddings_alignn_fidelity")
    args = ap.parse_args()
    bad = [k for k in args.struct_aux if k not in ["crystal_system"] + STRUCT_REG_LABELS]
    if bad:
        sys.exit(f"unknown --struct_aux {bad}")
    if "spacegroup" in args.struct_aux:
        sys.exit("spacegroup is reserved as a held-out label for Experiment A")

    sfx = f"_{args.run_name}" if args.run_name else ""
    args.model_dir = os.path.join(args.base_dir, "models", f"alignn_teacher_fidelity{sfx}")
    args.pack_dir_name = args.pack_dir_name + sfx
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    banner(f"FIDELITY-AWARE MULTI-TASK ALIGNN TEACHER | stage {args.stage} | device {DEVICE} | "
           f"torch {torch.__version__} | dgl {dgl.__version__}")
    energy_cols = detect_energy_cols(args)
    if args.stage in ("all", "cache"):
        for sp in ("train", "val", "test"):
            build_cache(sp, args, energy_cols)
        leakage_check(args)
    if args.stage in ("all", "train"):
        if args.stage == "train":
            leakage_check(args)
        train(args, energy_cols)
    if args.stage in ("all", "export"):
        export(args, energy_cols)


if __name__ == "__main__":
    main()
