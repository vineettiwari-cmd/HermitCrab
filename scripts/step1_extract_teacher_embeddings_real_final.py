#!/usr/bin/env python3
"""
STEP 1 v2 — Extract frozen ALIGNN teacher embeddings (run ONCE per split).

Adapted to the actual on-disk graph cache layout:
    data/alignn_teacher_graphs/{train,val,test}/
        graphs_NNNNN.bin        (DGL saved graphs)
        metadata_NNNNN.json     (per-graph metadata)
        manifest.json           (overall split index)

Produces, for every composition in the teacher split, ONE structural
embedding z_struct (the pooled graph vector fed to ALIGNN's final
regression layer) plus the teacher's own bandgap prediction.

Design decisions (state these in the Methods section):
  * Teacher is FROZEN (epoch-22 best checkpoint). Never updated.
  * One structure per composition: the lowest-energy polymorph
    (thermodynamic convention for "the" structure of a composition).
    Falls back to the first record + a loud warning if no energy
    column exists in the teacher CSV.
  * Only the SELECTED structures are run through the network
    (not all ~21k records) -> less compute and heat.
  * Graphs are read from the sharded on-disk cache built earlier:
    no graph construction happens here (unless line-graphs are
    missing, in which case they are built on the fly).

Usage:
    python3 step1_extract_teacher_embeddings_v2.py              # all splits
    python3 step1_extract_teacher_embeddings_v2.py --splits val
    python3 step1_extract_teacher_embeddings_v2.py --splits train val --batch_size 32
"""
import os
import sys
import json
import time
import glob
import re
import argparse
from collections import OrderedDict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import dgl

from alignn.models.alignn import ALIGNN, ALIGNNConfig

# Try importing Graph for line-graph construction fallback
try:
    from alignn.graphs import Graph as ALIGNNGraph
except ImportError:
    try:
        from jarvis.core.graphs import Graph as ALIGNNGraph
    except ImportError:
        ALIGNNGraph = None

# =====================================================================
# PATHS — edit if your layout differs
# =====================================================================
BASE_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/"
SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")
GRAPH_CACHE_DIR = os.path.join(BASE_DIR, "data", "alignn_teacher_graphs")
TEACHER_CKPT = os.path.join(BASE_DIR, "models", "alignn_teacher",
                            "alignn_teacher_bandgap_best.pt")
OUT_DIR = os.path.join(BASE_DIR, "models", "alignment", "teacher_embeddings")
os.makedirs(OUT_DIR, exist_ok=True)

COMPOSITION_COLUMN = "composition_group_id"
# First column in this list that exists AND has data is used to pick
# the lowest-energy polymorph per composition.
ENERGY_COLUMN_CANDIDATES = [
    "e_above_hull", "ehull", "energy_above_hull",
    "formation_energy", "formation_energy_per_atom", "formation_energy_peratom",
]

BATCH_SIZE = 64
MAX_SHARDS_IN_RAM = 2
USE_AMP = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")




# =====================================================================
# GRAPH CACHE — auto-detects the on-disk format
# =====================================================================
def discover_shards(split_dir):
    """Find all shard files in a split directory.

    Expected naming: graphs_NNNNN.bin  +  metadata_NNNNN.json
    Returns a sorted list of shard indices (integers).
    """
    pattern = os.path.join(split_dir, "graphs_*.bin")
    files = sorted(glob.glob(pattern))
    indices = []
    for f in files:
        m = re.search(r"graphs_(\d+)\.bin$", f)
        if m:
            indices.append(int(m.group(1)))
    if not indices:
        raise FileNotFoundError(
            f"No graphs_*.bin files found in {split_dir}.\n"
            f"Contents: {os.listdir(split_dir)[:20]}")
    return sorted(indices)


def load_manifest(split_dir):
    """Load the manifest.json for a split directory.

    Handles multiple possible formats:
      - {"entries": [...]}        (list of entry dicts)
      - {"shards": [...]}        (list of shard dicts)
      - [entry, entry, ...]      (bare list)
      - {"n_graphs": N, ...}     (summary with per-shard metadata files)
    """
    mp = os.path.join(split_dir, "manifest.json")
    if not os.path.exists(mp):
        print(f"  [WARN] No manifest.json in {split_dir}, "
              f"will use metadata files only")
        return None

    with open(mp) as f:
        raw = json.load(f)

    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("entries", "data", "records", "items"):
            if key in raw and isinstance(raw[key], list):
                return raw[key]
        # Might just be a summary dict; return it for inspection
        return raw
    return raw


def load_shard_metadata(split_dir, shard_idx):
    """Load metadata_NNNNN.json for a specific shard."""
    mp = os.path.join(split_dir, f"metadata_{shard_idx:05d}.json")
    if not os.path.exists(mp):
        # Try without zero-padding
        mp = os.path.join(split_dir, f"metadata_{shard_idx}.json")
    if not os.path.exists(mp):
        raise FileNotFoundError(
            f"No metadata file for shard {shard_idx} in {split_dir}")

    with open(mp) as f:
        meta = json.load(f)
    # Could be a list of dicts or a dict with a "records" key
    if isinstance(meta, list):
        return meta
    if isinstance(meta, dict):
        for key in ("records", "entries", "data", "items"):
            if key in meta and isinstance(meta[key], list):
                return meta[key]
        # Single-entry shard?
        return [meta]
    raise ValueError(f"Unexpected metadata format in {mp}: {type(meta)}")


class ShardCache:
    """LRU cache for DGL graph shards.

    Loads graphs_NNNNN.bin and figures out the format:
      - If #graphs == 2 * #metadata_entries: interleaved [g0,lg0,g1,lg1,...]
      - If #graphs == #metadata_entries: atom graphs only, build lg on-the-fly
    """

    def __init__(self, split_dir, max_shards=2):
        self.split_dir = split_dir
        self.max_shards = max_shards
        self._cache = OrderedDict()     # shard_idx -> (graphs, lgraphs)
        self._format_detected = None    # "interleaved" or "atoms_only"

    def get(self, shard_idx, n_expected=None):
        """Return (graphs_list, lgraphs_list) for a shard."""
        if shard_idx in self._cache:
            self._cache.move_to_end(shard_idx)
            return self._cache[shard_idx]

        gp = os.path.join(self.split_dir, f"graphs_{shard_idx:05d}.bin")
        if not os.path.exists(gp):
            gp = os.path.join(self.split_dir, f"graphs_{shard_idx}.bin")

        all_g, _ = dgl.load_graphs(gp)
        n_total = len(all_g)

        if n_expected is not None and n_total == 2 * n_expected:
            # Interleaved: [g0, lg0, g1, lg1, ...]
            if self._format_detected is None:
                self._format_detected = "interleaved"
                print(f"  [CACHE] Format detected: interleaved (g+lg), "
                      f"{n_total} graphs = {n_expected} pairs")
            graphs = all_g[0::2]
            lgraphs = all_g[1::2]

        elif n_expected is not None and n_total == n_expected:
            # Atoms only: need to build line graphs
            if self._format_detected is None:
                self._format_detected = "atoms_only"
                print(f"  [CACHE] Format detected: atoms only, "
                      f"{n_total} graphs. Line-graphs built on the fly.")
            graphs = all_g
            lgraphs = [self._build_line_graph(g) for g in all_g]

        else:
            # Unknown: try to infer
            if self._format_detected == "interleaved" and n_total % 2 == 0:
                graphs = all_g[0::2]
                lgraphs = all_g[1::2]
            elif self._format_detected == "atoms_only":
                graphs = all_g
                lgraphs = [self._build_line_graph(g) for g in all_g]
            else:
                # Default assumption: atoms-only if odd or no info
                # Try interleaved first if even
                if n_total % 2 == 0 and n_total > 0:
                    # Heuristic: check if even-indexed graphs have different
                    # structure from odd-indexed ones (atom graph has 'atom_features',
                    # line graph has 'r' edge features and different node features)
                    g0 = all_g[0]
                    g1 = all_g[1] if n_total > 1 else None
                    if (g1 is not None and
                            g0.num_nodes() != g1.num_nodes() and
                            'r' in g1.edata):
                        self._format_detected = "interleaved"
                        graphs = all_g[0::2]
                        lgraphs = all_g[1::2]
                    else:
                        self._format_detected = "atoms_only"
                        graphs = all_g
                        lgraphs = [self._build_line_graph(g) for g in all_g]
                else:
                    self._format_detected = "atoms_only"
                    graphs = all_g
                    lgraphs = [self._build_line_graph(g) for g in all_g]

                if self._format_detected:
                    print(f"  [CACHE] Auto-detected format: {self._format_detected}")

        self._cache[shard_idx] = (graphs, lgraphs)
        while len(self._cache) > self.max_shards:
            self._cache.popitem(last=False)
        return graphs, lgraphs

    @staticmethod
    def _build_line_graph(g):
        """Build a line-graph from an atom graph using DGL."""
        lg = g.line_graph(shared=True)
        # ALIGNN expects line-graph node features = bond angle features
        # If not present, initialize with zeros matching expected dim
        if lg.num_nodes() > 0 and 'h' not in lg.ndata:
            lg.ndata['h'] = torch.zeros(lg.num_nodes(), 40)
        return lg


def build_shard_index(split_dir, split, shard_indices):
    """Build a DataFrame mapping every graph in this split to its
    shard_idx and local_idx, plus any metadata columns.

    Returns: DataFrame with columns [shard_idx, local_idx, ...metadata...]
    """
    rows = []
    for si in shard_indices:
        meta = load_shard_metadata(split_dir, si)
        for local_idx, entry in enumerate(meta):
            row = {"shard_idx": si, "local_idx": local_idx}
            if isinstance(entry, dict):
                row.update(entry)
            rows.append(row)
    df = pd.DataFrame(rows)
    print(f"  [{split}] Shard index built: {len(df):,} entries "
          f"across {len(shard_indices)} shards")
    return df


# =====================================================================
# Teacher loading + embedding hook
# =====================================================================
def load_teacher():
    print(f"Loading teacher checkpoint: {TEACHER_CKPT}")
    ckpt = torch.load(TEACHER_CKPT, map_location="cpu", weights_only=False)

    cfg = ckpt.get("config", None)
    try:
        config = ALIGNNConfig(**cfg) if cfg else None
    except Exception as e:
        print(f"  (config from checkpoint failed: {e}; using training defaults)")
        config = None

    if config is None:
        config = ALIGNNConfig(
            name="alignn", alignn_layers=4, gcn_layers=4,
            atom_input_features=92, edge_input_features=80,
            triplet_input_features=40, embedding_features=64,
            hidden_features=256, output_features=1, link="identity",
            zero_inflated=False, classification=False, num_classes=2,
            extra_features=0)

    model = ALIGNN(config=config)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(DEVICE).eval()
    for p in model.parameters():
        p.requires_grad = False

    print(f"  Best epoch in checkpoint: {ckpt.get('epoch')}, "
          f"val MAE: {ckpt.get('best_val_mae')}")
    return model, ckpt


def find_regression_head(model):
    """Locate the final Linear layer (output_features=1) for the hook."""
    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        return model.fc
    last = None
    for m in model.modules():
        if isinstance(m, nn.Linear) and m.out_features == 1:
            last = m
    if last is None:
        raise RuntimeError(
            "Could not locate ALIGNN's final regression layer for the hook")
    return last


class PreHeadHook:
    """Captures the INPUT of the final Linear layer = pooled graph embedding."""
    def __init__(self, head):
        self.emb = None
        head.register_forward_pre_hook(self._hook)

    def _hook(self, module, inputs):
        self.emb = inputs[0].detach()


# =====================================================================
# Graph batching
# =====================================================================
def batch_from_rows(rows, cache):
    """Collect graphs from the shard cache and batch them for ALIGNN.

    Args:
        rows: DataFrame slice with shard_idx, local_idx columns
        cache: ShardCache instance

    Returns:
        (batched_g, batched_lg, lattice_placeholder)
    """
    gs, lgs = [], []
    for _, r in rows.iterrows():
        si = int(r["shard_idx"])
        li = int(r["local_idx"])
        # Pass n_expected from metadata if we have it cached
        graphs, lgraphs = cache.get(si)
        if li >= len(graphs):
            raise IndexError(
                f"local_idx {li} out of range for shard {si} "
                f"which has {len(graphs)} graphs")
        gs.append(graphs[li])
        lgs.append(lgraphs[li])

    g = dgl.batch(gs)
    lg = dgl.batch(lgs)
    # Lattice placeholder: only used by ALIGNN for gradient/stress modes
    lattice = torch.zeros(len(rows), 3, 3)
    return g, lg, lattice


# =====================================================================
# Polymorph selection (one structure per composition)
# =====================================================================
def select_one_structure_per_composition(shard_index, split):
    """Pick ONE structure per composition_group_id.

    Priority: lowest energy polymorph (using energy data from teacher CSV).
    Fallback: first record per composition (with warning).
    """
    csv_path = os.path.join(SPLITS_DIR, f"teacher_{split}.csv")
    if not os.path.exists(csv_path):
        # Try without teacher_ prefix
        csv_path = os.path.join(SPLITS_DIR, f"{split}.csv")

    # Try to find energy column from the teacher CSV
    energy_col = None
    if os.path.exists(csv_path):
        df_csv = pd.read_csv(csv_path, low_memory=False)
        for c in ENERGY_COLUMN_CANDIDATES:
            if c in df_csv.columns:
                vals = pd.to_numeric(df_csv[c], errors="coerce")
                if vals.notna().sum() > 0:
                    energy_col = c
                    break

    # Also check if energy info is in the shard metadata itself
    if energy_col is None:
        for c in ENERGY_COLUMN_CANDIDATES:
            if c in shard_index.columns:
                vals = pd.to_numeric(shard_index[c], errors="coerce")
                if vals.notna().sum() > 0:
                    energy_col = c
                    break

    # Find the composition column in shard_index
    comp_col = None
    for cand in [COMPOSITION_COLUMN, "composition_group_id",
                 "composition", "formula", "comp_group"]:
        if cand in shard_index.columns:
            comp_col = cand
            break

    if comp_col is None:
        print(f"  [{split}] WARNING: no composition column found in metadata. "
              f"Available columns: {list(shard_index.columns)}")
        print(f"  [{split}] Using ALL records (no polymorph dedup)")
        shard_index["_comp_key"] = range(len(shard_index))
        comp_col = "_comp_key"
    else:
        shard_index["_comp_key"] = shard_index[comp_col].astype(str)

    m = shard_index.copy()

    if energy_col is not None and energy_col in m.columns:
        m["_energy"] = pd.to_numeric(m[energy_col], errors="coerce")
        print(f"  [{split}] Polymorph selection by lowest '{energy_col}'")
    elif energy_col is not None and os.path.exists(csv_path):
        # Try to merge energy from CSV
        # Need a join key: source_id or index
        for jk in ["source_id", "id", "material_id"]:
            if jk in m.columns and jk in df_csv.columns:
                energy_map = df_csv.set_index(jk)[energy_col]
                m["_energy"] = m[jk].map(energy_map)
                m["_energy"] = pd.to_numeric(m["_energy"], errors="coerce")
                print(f"  [{split}] Polymorph selection by '{energy_col}' "
                      f"(joined on '{jk}')")
                break
        else:
            m["_energy"] = np.nan
            print(f"  [{split}] WARNING: could not join energy column. "
                  f"Falling back to first record per composition.")
    else:
        m["_energy"] = np.nan
        print(f"  [{split}] WARNING: no energy column found. "
              f"Falling back to first record per composition. "
              f"State this limitation in the paper.")

    counts = m.groupby("_comp_key").size().rename("n_structures")
    m = m.sort_values(["_comp_key", "_energy"], na_position="last")
    sel = m.drop_duplicates("_comp_key", keep="first").copy()
    sel = sel.join(counts, on="_comp_key")

    # Sort by shard_idx, local_idx for sequential cache access
    sel["_order"] = sel["shard_idx"] * 10_000_000 + sel["local_idx"]
    sel = sel.sort_values("_order").reset_index(drop=True)

    print(f"  [{split}] {len(shard_index):,} structural records -> "
          f"{len(sel):,} unique compositions "
          f"(mean {counts.mean():.2f} structures/comp, max {counts.max()})")

    return sel, energy_col, comp_col


# =====================================================================
# Extraction
# =====================================================================
@torch.no_grad()
def extract_split(split, model, hook, ckpt, batch_size, max_shards=2):
    split_dir = os.path.join(GRAPH_CACHE_DIR, split)
    if not os.path.isdir(split_dir):
        print(f"\n[SKIP] {split_dir} does not exist")
        return None

    print(f"\n{'='*80}")
    print(f"EXTRACTING EMBEDDINGS: {split}")
    print(f"{'='*80}")

    # Discover shards
    shard_indices = discover_shards(split_dir)
    print(f"  Found {len(shard_indices)} shards: "
          f"[{shard_indices[0]}..{shard_indices[-1]}]")

    # Build the shard index from metadata files
    shard_index = build_shard_index(split_dir, split, shard_indices)

    # Read manifest for extra info
    manifest_data = load_manifest(split_dir)
    if isinstance(manifest_data, dict) and not isinstance(manifest_data, list):
        print(f"  Manifest summary: { {k: v for k, v in manifest_data.items() if not isinstance(v, (list, dict))} }")

    # Select one structure per composition
    sel, energy_col, comp_col = select_one_structure_per_composition(
        shard_index, split)

    # Set up shard cache with format auto-detection
    cache = ShardCache(split_dir, max_shards)

    # Pre-detect format using the first shard
    first_shard = shard_indices[0]
    first_meta = load_shard_metadata(split_dir, first_shard)
    cache.get(first_shard, n_expected=len(first_meta))

    z_list, pred_list = [], []
    comp_ids = []
    n = len(sel)
    t0 = time.time()

    for start in range(0, n, batch_size):
        rows = sel.iloc[start:start + batch_size]
        g, lg, lattice = batch_from_rows(rows, cache)
        g = g.to(DEVICE)
        lg = lg.to(DEVICE)
        lattice = lattice.to(DEVICE)

        with torch.amp.autocast("cuda",
                                enabled=USE_AMP and DEVICE.type == "cuda",
                                dtype=torch.float16):
            out = model((g, lg, lattice))

        z_list.append(hook.emb.float().cpu())
        pred_list.append(out.view(-1).float().cpu())

        # Collect composition IDs
        if comp_col and comp_col != "_comp_key":
            comp_ids.extend(rows[comp_col].astype(str).tolist())
        else:
            comp_ids.extend(rows["_comp_key"].astype(str).tolist())

        done = min(start + batch_size, n)
        if ((start // batch_size) + 1) % 50 == 0 or done >= n:
            el = time.time() - t0
            eta = el / done * (n - done) if done > 0 else 0
            print(f"  [{split}] {done:,}/{n:,}  "
                  f"elapsed {el:.0f}s  ETA {eta:.0f}s")

    z = torch.cat(z_list)
    pred = torch.cat(pred_list)

    assert z.shape[0] == n, f"Expected {n} embeddings, got {z.shape[0]}"
    assert torch.isfinite(z).all(), "Non-finite embeddings produced!"

    # Build the output pack (same format as step2 expects)
    pack = {
        "split": split,
        "composition_ids": comp_ids,
        "z_struct": z,                                  # [N, d_teacher] float32
        "teacher_pred": pred,                           # [N] teacher bandgap (eV)
        "n_structures": torch.tensor(
            sel["n_structures"].values if "n_structures" in sel.columns
            else np.ones(n, dtype=np.int64)),
        "energy_column_used": energy_col,
        "teacher_checkpoint": TEACHER_CKPT,
        "teacher_epoch": ckpt.get("epoch"),
        "graph_cache_format": cache._format_detected,
    }

    # Include selected_global_index if we have it
    if "global_index" in sel.columns:
        pack["selected_global_index"] = torch.tensor(
            sel["global_index"].values)

    out_path = os.path.join(OUT_DIR, f"teacher_embeddings_{split}.pt")
    torch.save(pack, out_path)

    print(f"\n  [{split}] SAVED: {out_path}")
    print(f"    Shape:          {tuple(z.shape)}")
    print(f"    mean|z|:        {z.abs().mean():.4f}")
    print(f"    std(z):         {z.std():.4f}")
    print(f"    pred range:     [{pred.min():.3f}, {pred.max():.3f}] eV")
    print(f"    compositions:   {len(comp_ids):,}")
    print(f"    unique comp_ids:{len(set(comp_ids)):,}")

    return pack


# =====================================================================
# MAIN
# =====================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Extract ALIGNN teacher embeddings from graph cache")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                    help="Which splits to process")
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                    help="Batch size for forward pass (default: 64)")
    ap.add_argument("--max_shards", type=int, default=2,
                    help="Max shards cached in RAM (default: 2)")
    args = ap.parse_args()

    max_shards = args.max_shards

    print("=" * 80)
    print("STEP 1 v2: Extract frozen ALIGNN teacher embeddings")
    print("=" * 80)
    print(f"Graph cache:  {GRAPH_CACHE_DIR}")
    print(f"Teacher ckpt: {TEACHER_CKPT}")
    print(f"Output dir:   {OUT_DIR}")
    print(f"Device:       {DEVICE}")
    print(f"Batch size:   {args.batch_size}")
    print(f"Splits:       {args.splits}")
    print()

    # Verify graph cache exists
    if not os.path.isdir(GRAPH_CACHE_DIR):
        print(f"ERROR: Graph cache directory not found: {GRAPH_CACHE_DIR}")
        sys.exit(1)
    available = [d for d in os.listdir(GRAPH_CACHE_DIR)
                 if os.path.isdir(os.path.join(GRAPH_CACHE_DIR, d))]
    print(f"Available split directories: {available}")

    try:
        model, ckpt = load_teacher()
        head = find_regression_head(model)
        hook = PreHeadHook(head)
        print(f"Embedding dimension (input to regression head): "
              f"{head.in_features}")

        results = {}
        for split in args.splits:
            pack = extract_split(split, model, hook, ckpt, args.batch_size,
                                    max_shards=max_shards)
            if pack is not None:
                results[split] = {
                    "compositions": len(pack["composition_ids"]),
                    "d_teacher": pack["z_struct"].shape[1],
                }

        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        for split, info in results.items():
            print(f"  {split}: {info['compositions']:,} compositions, "
                  f"d_teacher={info['d_teacher']}")

        # Cross-split composition leakage check
        packs_check = {}
        for split in results:
            p = os.path.join(OUT_DIR, f"teacher_embeddings_{split}.pt")
            packs_check[split] = torch.load(p, map_location="cpu",
                                            weights_only=False)
        splits_list = list(packs_check.keys())
        for i, s1 in enumerate(splits_list):
            for s2 in splits_list[i+1:]:
                c1 = set(packs_check[s1]["composition_ids"])
                c2 = set(packs_check[s2]["composition_ids"])
                overlap = c1 & c2
                if overlap:
                    print(f"\n  WARNING: {len(overlap)} compositions "
                          f"overlap between {s1} and {s2}!")
                    print(f"  Examples: {list(overlap)[:5]}")
                else:
                    print(f"  {s1} ∩ {s2}: 0 overlap  ✓")

        print(f"\nDone. Next: python3 step2_align_crabnet_to_alignn.py "
              f"--ablation full")

    except Exception:
        raise


if __name__ == "__main__":
    main()
