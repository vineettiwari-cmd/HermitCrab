#!/usr/bin/env python3
"""
STEP 2 -- Cross-modal alignment of the composition-only CrabNet student
to the frozen, structure-aware ALIGNN teacher.

FOUR losses (each toggleable, so the ablation table is just 4 runs):
  L_label     fidelity-weighted Huber vs ground-truth DFT bandgap
              (ALL rows of the master split, overlap or not)
  L_pred      student prediction -> teacher prediction        (overlap rows;
              by default Tier-1 rows only, see --pred_tier1_only)
  L_latent    projected student embedding -> teacher z_struct (overlap rows)
  L_contrast  symmetric InfoNCE between student and teacher embeddings of
              the SAME composition; different compositions are negatives.
              Rows sharing a composition inside a batch (e.g. multiple
              fidelity tiers) are NOT treated as negatives of each other.

TWO PHASES
  Phase A (warm-up): student frozen, only projection heads train. This
          stops randomly-initialised projection heads from sending large
          gradients into the pretrained encoder.
  Phase B: everything unfrozen with discriminative learning rates
          (encoder small, tier heads medium, projections large).

v2 CHANGES
  v4: teacher switch (TEACHER_EMB_DIR / TEACHER_TAG environment variables) and,
  for fidelity-aware teacher packs (teacher_pred_by_tier), L_pred on all three
  student heads against the three teacher tier heads (--pred_by_tier, automatic).
  --pred_tier1_only (default ON): the ALIGNN teacher has a single, tier-blind
          output that behaves like a semilocal (GGA-level) predictor -- on the
          test set its Tier-3 bias is about -0.94 eV.  Using it as a soft target
          for Tier-2/Tier-3 rows would pull the student's high-fidelity heads
          towards GGA values.  With the mask, L_pred is applied only to Tier-1
          overlap rows.  L_latent and L_contrast still use ALL overlap rows
          (they carry structure information, not a fidelity-specific gap).
          Disable with --no-pred_tier1_only to reproduce the v1 behaviour.
  Default run name now encodes preset, mask and seed, e.g. "pred_t1pred_s42",
          so repeated seeds never overwrite each other or the v1 runs.

v3 FIXES (student must be read exactly as stage A trained it)
  * Transformer layers use norm_first=True (pre-norm), as in
    train_crabnet_student.py.  The previous script built post-norm layers;
    the weights loaded without error but were applied in the wrong order,
    so the pretrained student was effectively scrambled (baseline val MAE
    0.99 eV instead of ~0.26 eV).
  * Bandgap heads output NORMALISED values, (gap - mean)/std with the
    stage-A training statistics.  Losses are computed in that normalised
    space (labels and teacher predictions are normalised); all reported
    metrics and saved predictions are converted back to eV.
  * Formula input = column 'formula_norm', elements sorted alphabetically,
    max elements read from the checkpoint (9), no silent truncation --
    identical to stage A.
  * Label loss = tier-weighted Huber normalised by the weight sum, as in
    stage A.
  * Self-check: the untouched student is evaluated on validation before
    alignment; if its MAE differs from the stage-A validation MAE by more
    than --baseline_tol (0.02 eV) the run stops.

INFERENCE needs only: formula (+ which fidelity head you want).
  Predictions in eV = head_output * bandgap_std + bandgap_mean
  (both saved in every checkpoint under "bandgap_stats").
ALIGNN is never loaded in this script.

Usage (ablation rows c-f of the paper's table):
    python3 step2_align_crabnet_to_alignn.py --ablation label
    python3 step2_align_crabnet_to_alignn.py --ablation pred
    python3 step2_align_crabnet_to_alignn.py --ablation pred_latent
    python3 step2_align_crabnet_to_alignn.py --ablation full
"""
import os
import sys
import json
import time
import math
import pickle
import random
import argparse
import subprocess
import re
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from pymatgen.core import Composition

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
torch.set_num_threads(4)

# =====================================================================
# PATHS
# =====================================================================
BASE_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/"
SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")
STUDENT_DIR = os.path.join(BASE_DIR, "models", "crabnet_student")
STUDENT_CKPT = os.path.join(STUDENT_DIR, "crabnet_stageA_best.pt")
STUDENT_CFG = os.path.join(STUDENT_DIR, "crabnet_stageA_config.json")
# Teacher switch: export TEACHER_EMB_DIR=<folder with teacher_embeddings_{split}.pt> to use another
# teacher (e.g. the fidelity-aware ALIGNN), and TEACHER_TAG=_alignnfid so its runs get their own names.
TEACHER_EMB_DIR = os.environ.get("TEACHER_EMB_DIR",
                                 os.path.join(BASE_DIR, "models", "alignment", "teacher_embeddings"))
TEACHER_TAG = os.environ.get("TEACHER_TAG", "")
ALIGN_ROOT = os.path.join(BASE_DIR, "models", "alignment")
STUDENT_RESULTS = os.path.join(STUDENT_DIR, "crabnet_stageA_results.json")
PARSE_CACHE = None          # set in build_student_from_checkpoint (depends on input encoding)
os.makedirs(ALIGN_ROOT, exist_ok=True)

MASTER_FILES = {
    "train": os.path.join(SPLITS_DIR, "student_train.csv"),
    "val": os.path.join(SPLITS_DIR, "student_val.csv"),
    "test": os.path.join(SPLITS_DIR, "student_test.csv"),
}

# Column names in the master split files -- edit if your stage-A files differ
TARGET_COLUMN = "bandgap_value"
FORMULA_COLUMN = "formula_norm"     # same column stage A was trained on
TIER_COLUMN = "tier"
COMPOSITION_COLUMN = "composition_group_id"

TIER_MAP = {
    "TIER_1": 0, "TIER1": 0, "TIER_1_LOW": 0, "TIER1_LOW": 0,
    "TIER_2": 1, "TIER2": 1, "TIER_2_MEDIUM": 1, "TIER2_MEDIUM": 1,
    "TIER_3": 2, "TIER3": 2, "TIER_3_HIGH": 2, "TIER3_HIGH": 2,
}
TIER_LOSS_WEIGHTS = [1.0, 2.0, 4.0]   # Tier1 least trusted ... Tier3 most trusted

# =====================================================================
# HYPERPARAMETERS (defaults; most overridable from the command line)
# =====================================================================
MAX_ELEMENTS = 9              # overwritten from the stage-A checkpoint
BG_MEAN, BG_STD = None, None  # stage-A bandgap normalisation, read from the checkpoint
HUBER_BETA = 1.0
LR_ENCODER = 1e-4
LR_HEADS = 2e-4
LR_PROJ = 1e-3
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 5.0
PATIENCE = 10
SELECT_ALIGN_WEIGHT = 0.10   # checkpoint score = val_MAE + w * (1 - val_cosine)
USE_AMP = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

PRESETS = {  # lambda_label, lambda_pred, lambda_latent, lambda_contrast
    "label":       (1.0, 0.0, 0.0, 0.0),
    "pred":        (1.0, 0.3, 0.0, 0.0),
    "pred_latent": (1.0, 0.3, 1.0, 0.0),
    "full":        (1.0, 0.3, 1.0, 0.5),
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)



# =====================================================================
# CRABNET STUDENT ARCHITECTURE  (must match your stage-A script)
# =====================================================================
ELEMENT_LIST = [
    "H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S",
    "Cl","Ar","K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga",
    "Ge","As","Se","Br","Kr","Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd",
    "Ag","Cd","In","Sn","Sb","Te","I","Xe","Cs","Ba","La","Ce","Pr","Nd","Pm",
    "Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu","Hf","Ta","W","Re","Os",
    "Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn","Fr","Ra","Ac","Th","Pa",
    "U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr","Rf","Db","Sg",
    "Bh","Hs","Mt","Ds","Rg","Cn","Nh","Fl","Mc","Lv","Ts","Og",
]
ELEMENT_TO_IDX = {el: i + 1 for i, el in enumerate(ELEMENT_LIST)}
PAD_IDX = 0
VOCAB_SIZE = len(ELEMENT_LIST) + 1


class FractionalEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

    def forward(self, frac):
        pos = frac.unsqueeze(-1) * 100.0
        div = torch.exp(torch.arange(0, self.d_model, 2, device=frac.device).float()
                        * (-np.log(10000.0) / self.d_model))
        pe = torch.zeros(frac.shape[0], frac.shape[1], self.d_model, device=frac.device)
        pe[:, :, 0::2] = torch.sin(pos * div)
        pe[:, :, 1::2] = torch.cos(pos * div)
        return pe


class PropertyHead(nn.Module):
    """MLP head matching the checkpoint: Linear->GELU->Dropout->Linear->GELU->Linear."""
    def __init__(self, d_model):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(d_model, d_model // 2),   # 0
            nn.GELU(),                           # 1
            nn.Dropout(0.1),                     # 2
            nn.Linear(d_model // 2, 64),         # 3
            nn.GELU(),                           # 4
            nn.Linear(64, 1),                    # 5
        )

    def forward(self, x):
        return self.network(x)


class CrabNetEncoder(nn.Module):
    def __init__(self, d_model, n_heads, n_layers, ff_dim, dropout=0.1):
        super().__init__()
        self.element_embedding = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=PAD_IDX)
        self.fractional_encoding = FractionalEncoding(d_model)
        # norm_first=True: stage A used PRE-norm layers.  Must match exactly.
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                           dim_feedforward=ff_dim, dropout=dropout,
                                           activation="gelu", batch_first=True,
                                           norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers,
                                                 enable_nested_tensor=False)
        self.pool_attention = nn.Linear(d_model, 1)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, elem_idx, frac, mask):
        x = self.element_embedding(elem_idx) + self.fractional_encoding(frac)
        enc = self.transformer(x, src_key_padding_mask=~mask)
        a = self.pool_attention(enc).squeeze(-1).masked_fill(~mask, float("-inf"))
        w = F.softmax(a, dim=-1).unsqueeze(-1)
        return self.output_norm(torch.sum(enc * w, dim=1))


class CrabNetStudent(nn.Module):
    def __init__(self, d_model, n_heads, n_layers, ff_dim):
        super().__init__()
        self.encoder = CrabNetEncoder(d_model, n_heads, n_layers, ff_dim)
        # Bandgap heads: 0=Tier1(GGA/PBE), 1=Tier2(mid), 2=Tier3(HSE)
        self.bandgap_heads = nn.ModuleList([PropertyHead(d_model) for _ in range(3)])
        # Auxiliary heads (loaded from checkpoint but not used in alignment)
        self.auxiliary_heads = nn.ModuleDict()

    def forward(self, elem_idx, frac, mask):
        z = self.encoder(elem_idx, frac, mask)
        return (z, self.bandgap_heads[0](z).squeeze(-1),
                self.bandgap_heads[1](z).squeeze(-1),
                self.bandgap_heads[2](z).squeeze(-1))


def build_student_from_checkpoint(allow_extra_keys):
    """Infers d_model / n_layers / ff_dim from the checkpoint tensors
    themselves (reliable). n_heads cannot be inferred from shapes, so it is
    read from the config json -- a WRONG value would load silently but give
    wrong attention, so it is printed prominently for you to verify."""
    global MAX_ELEMENTS, BG_MEAN, BG_STD, PARSE_CACHE, STUDENT_EPOCH
    ckpt = torch.load(STUDENT_CKPT, map_location="cpu", weights_only=False)
    STUDENT_EPOCH = int(ckpt["epoch"]) if isinstance(ckpt, dict) and "epoch" in ckpt else None
    sd = ckpt.get("model_state_dict", ckpt)

    # ---- stage-A input encoding and target normalisation ----
    rc = ckpt.get("run_config") or {}
    if not rc and os.path.exists(STUDENT_CFG):
        rc = json.load(open(STUDENT_CFG))
    stats = (rc.get("property_stats") or {}).get(TARGET_COLUMN)
    if stats is None:
        raise RuntimeError(f"No normalisation stats for '{TARGET_COLUMN}' in the stage-A checkpoint/config. "
                           "Step 2 cannot convert the student's outputs to eV.")
    BG_MEAN, BG_STD = float(stats["mean"]), float(stats["std"])
    MAX_ELEMENTS = int(rc.get("max_elements_per_formula", MAX_ELEMENTS))
    fcol = rc.get("formula_column", FORMULA_COLUMN)
    if fcol != FORMULA_COLUMN:
        raise RuntimeError(f"Stage A used formula column '{fcol}' but step 2 is set to '{FORMULA_COLUMN}'.")
    PARSE_CACHE = os.path.join(ALIGN_ROOT, f"formula_parse_cache_stageA_{FORMULA_COLUMN}_max{MAX_ELEMENTS}.pkl")
    print(f"[STUDENT] bandgap normalisation: mean={BG_MEAN:.4f} eV, std={BG_STD:.4f} eV | "
          f"formula column '{FORMULA_COLUMN}', max elements {MAX_ELEMENTS}, alphabetical order, pre-norm layers")
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

    d_model = sd["encoder.element_embedding.weight"].shape[1]
    n_layers = len({k.split(".")[3] for k in sd if k.startswith("encoder.transformer.layers.")})
    ff_dim = sd["encoder.transformer.layers.0.linear1.weight"].shape[0]
    n_heads = 4
    if os.path.exists(STUDENT_CFG):
        cfg = json.load(open(STUDENT_CFG))
        n_heads = int(cfg.get("n_heads", cfg.get("model", {}).get("n_heads", 4)))
    n_heads = int(rc.get("n_heads", n_heads))
    print(f"[STUDENT] inferred d_model={d_model} n_layers={n_layers} ff_dim={ff_dim}; "
          f"n_heads={n_heads}  <-- VERIFY n_heads against your stage-A script")

    student = CrabNetStudent(d_model, n_heads, n_layers, ff_dim)

    # Discover and register auxiliary heads from checkpoint so they load cleanly
    aux_keys = {k.split(".")[1] for k in sd if k.startswith("auxiliary_heads.")}
    for name in sorted(aux_keys):
        student.auxiliary_heads[name] = PropertyHead(d_model)
    if aux_keys:
        print(f"[STUDENT] registering auxiliary heads from checkpoint: {sorted(aux_keys)}")

    missing, unexpected = student.load_state_dict(sd, strict=False)
    if missing:
        print(f"\n[STUDENT] WARNING: {len(missing)} missing keys: {missing[:8]}")
    if unexpected:
        print(f"[STUDENT] ignoring {len(unexpected)} unexpected keys: {unexpected[:4]}")
    if missing and not allow_extra_keys:
        print("  Rerun with --allow_extra_keys to proceed anyway.")
        sys.exit(1)
    print(f"[STUDENT] loaded {STUDENT_CKPT} (epoch {ckpt.get('epoch')}, "
          f"stage-A validation score {ckpt.get('best_validation_score')})")
    return student, d_model


# =====================================================================
# FORMULA PARSING (cached on disk; shared by all splits and ablations)
# =====================================================================
STUDENT_EPOCH = None


def stageA_reference_val_mae():
    """Stage-A validation bandgap MAE for THE SAME checkpoint epoch.
    Files from an older stage-A run (e.g. copied separately) are ignored,
    because comparing against them would give a false FAIL."""
    hist = os.path.join(STUDENT_DIR, "crabnet_stageA_history.csv")
    col = f"val_{TARGET_COLUMN}_mae"
    if STUDENT_EPOCH is not None and os.path.exists(hist):
        try:
            h = pd.read_csv(hist)
            row = h[h["epoch"] == STUDENT_EPOCH]
            score = "val_normalized_multi_property_score"
            same_run = (score not in h.columns) or int(h.loc[h[score].idxmin(), "epoch"]) == STUDENT_EPOCH
            if len(row) and col in h.columns and same_run:
                return float(row[col].iloc[0]), f"history.csv, epoch {STUDENT_EPOCH}"
            print(f"[SELF-CHECK] ignoring crabnet_stageA_history.csv: its best epoch is not "
                  f"{STUDENT_EPOCH}, so it belongs to a different stage-A run")
        except Exception:
            pass
    if os.path.exists(STUDENT_RESULTS):
        try:
            r = json.load(open(STUDENT_RESULTS))
            if STUDENT_EPOCH is not None and int(r.get("best_epoch", -1)) == STUDENT_EPOCH:
                return float(r["validation"]["property_metrics"][TARGET_COLUMN]["mae"]), \
                    f"results.json, epoch {STUDENT_EPOCH}"
            print(f"[SELF-CHECK] ignoring {os.path.basename(STUDENT_RESULTS)}: it is from epoch "
                  f"{r.get('best_epoch')}, not the loaded checkpoint (epoch {STUDENT_EPOCH})")
        except Exception:
            pass
    return None, None


def load_parse_cache():
    if os.path.exists(PARSE_CACHE):
        with open(PARSE_CACHE, "rb") as f:
            return pickle.load(f)
    return {}


def parse_formula(formula):
    """Identical to formula_to_element_fraction() in train_crabnet_student.py:
    alphabetical element order, no truncation, unknown elements are an error
    (the row is then dropped, as in stage A)."""
    comp = Composition(str(formula))
    items = sorted(comp.fractional_composition.as_dict().items(), key=lambda kv: kv[0])
    if len(items) > MAX_ELEMENTS:
        raise ValueError(f"{len(items)} elements > max_elements={MAX_ELEMENTS}")
    idx = np.zeros(MAX_ELEMENTS, np.int64)
    fr = np.zeros(MAX_ELEMENTS, np.float32)
    mk = np.zeros(MAX_ELEMENTS, bool)
    for i, (el, f) in enumerate(items):
        if el not in ELEMENT_TO_IDX:
            raise ValueError(f"unknown element {el}")
        idx[i], fr[i], mk[i] = ELEMENT_TO_IDX[el], float(f), True
    return idx, fr, mk


class AlignmentDataset(Dataset):
    def __init__(self, split, teacher_pack, parse_cache):
        print("=" * 90)
        print(f"LOADING {split.upper()} master split: {MASTER_FILES[split]}")
        df = pd.read_csv(MASTER_FILES[split], low_memory=False)
        need = [TARGET_COLUMN, TIER_COLUMN, FORMULA_COLUMN, COMPOSITION_COLUMN]
        miss = [c for c in need if c not in df.columns]
        if miss:
            raise ValueError(f"missing columns {miss} in {MASTER_FILES[split]}")
        df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
        df["_tier"] = df[TIER_COLUMN].map(lambda v: TIER_MAP.get(str(v).strip().upper()))
        df = df.dropna(subset=[TARGET_COLUMN, "_tier", FORMULA_COLUMN, COMPOSITION_COLUMN]).copy()
        df["_tier"] = df["_tier"].astype(int)

        # parse each UNIQUE formula once
        new = 0
        for f in df[FORMULA_COLUMN].unique():
            if f not in parse_cache:
                try:
                    parse_cache[f] = parse_formula(f)
                except Exception:
                    parse_cache[f] = None
                new += 1
        if new:
            print(f"  parsed {new:,} new formulas")
        ok = df[FORMULA_COLUMN].map(lambda f: parse_cache[f] is not None)
        print(f"  rows: {len(df):,}  unparseable dropped: {(~ok).sum():,}")
        df = df[ok].reset_index(drop=True)

        self.df = df
        self.elem = np.stack([parse_cache[f][0] for f in df[FORMULA_COLUMN]])
        self.frac = np.stack([parse_cache[f][1] for f in df[FORMULA_COLUMN]])
        self.mask = np.stack([parse_cache[f][2] for f in df[FORMULA_COLUMN]])
        self.target = df[TARGET_COLUMN].values.astype(np.float32)
        self.tier = df["_tier"].values.astype(np.int64)
        self.comp_int = pd.factorize(df[COMPOSITION_COLUMN])[0].astype(np.int64)

        comp2t = {c: i for i, c in enumerate(teacher_pack["composition_ids"])}
        self.teacher_idx = df[COMPOSITION_COLUMN].astype(str).map(comp2t).fillna(-1).astype(np.int64).values
        has_t = self.teacher_idx >= 0
        self.has_teacher = has_t
        first = pd.Series(self.teacher_idx[has_t]).drop_duplicates().index
        self.unique_overlap_indices = np.where(has_t)[0][first.values]
        print(f"  compositions: {df[COMPOSITION_COLUMN].nunique():,} | "
              f"rows with teacher embedding: {has_t.sum():,} ({100*has_t.mean():.1f}%) | "
              f"unique overlap compositions: {len(self.unique_overlap_indices):,}")
        print("  tier counts:", dict(pd.Series(self.tier).value_counts().sort_index()))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return (self.elem[i], self.frac[i], self.mask[i], self.target[i],
                self.tier[i], self.comp_int[i], self.teacher_idx[i])


def collate(batch):
    e, f, m, y, t, c, ti = zip(*batch)
    return (torch.from_numpy(np.stack(e)), torch.from_numpy(np.stack(f)),
            torch.from_numpy(np.stack(m)), torch.tensor(y), torch.tensor(t),
            torch.tensor(c), torch.tensor(ti))


# =====================================================================
# ALIGNED MODEL = student + projection heads
# =====================================================================
def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class AlignedStudent(nn.Module):
    def __init__(self, student, d_model, d_teacher, d_con=128):
        super().__init__()
        self.student = student
        self.latent_proj = mlp(d_model, 2 * d_model, d_teacher)   # student -> teacher space
        self.con_s = mlp(d_model, d_model, d_con)                  # contrastive, student side
        self.con_t = mlp(d_teacher, d_teacher, d_con)              # contrastive, teacher side
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, elem, frac, mask, tier):
        z, p1, p2, p3 = self.student(elem, frac, mask)
        allp = torch.stack([p1, p2, p3], 1)
        self.last_all_heads = allp                     # [B, 3] normalised; used by the all-heads L_pred
        sel = allp.gather(1, tier.unsqueeze(1)).squeeze(1)
        return z, sel

    def proj_params(self):
        return (list(self.latent_proj.parameters()) + list(self.con_s.parameters())
                + list(self.con_t.parameters()) + [self.logit_scale])


# =====================================================================
# LOSSES
# =====================================================================
def compute_losses(model, z, sel, y, tier, comp, has_t, zt_std, t_pred, lam, tier_w,
                   pred_tier1_only=True, pred_mode="auto", soft=None, z_ref=None):
    """t_pred: [B] teacher bandgap (old teacher) or [B,3] tier-specific teacher bandgaps
    (fidelity-aware teacher).
    pred_mode (with [B,3] teacher predictions):
      all_heads        every student head vs the matching teacher head on every row with a
                       structure (v4 behaviour; soft labels outnumber real Tier-2/3 labels ~25:1)
      missing_raw      soft label for head k ONLY where the composition has no real tier-k label
                       in train; target = teacher tier-k prediction; weighted by soft["w"][k]
      missing_anchored as missing_raw, but target = the composition's REAL Tier-1 label (mean)
                       + the teacher's predicted shift (tier k - tier 1); head 1 is never softened
                       when a real Tier-1 label exists. Rows without a real Tier-1 anchor get no
                       Tier-2/3 soft label.
    soft = {"miss": [B,3] bool, "anchor": [B] eV (nan = none), "w": [3] per-tier weight}
    The soft-label weights are set once from the training set so that the TOTAL soft weight of
    tier k equals pred_cap x the total real-label weight of tier k (see main()).
    z_ref: frozen stage-A embedding of each row (only when lam['anchor'] > 0): rows WITHOUT a
    structure are kept close to it, so aligning the structured rows does not drag the rest."""
    out = {}
    # The student's heads work in stage-A normalised units: compare like with like.
    y_n = (y.float() - BG_MEAN) / BG_STD
    per = F.smooth_l1_loss(sel.float(), y_n, beta=HUBER_BETA, reduction="none")
    w = tier_w[tier]
    out["label"] = (per * w).sum() / w.sum().clamp_min(1e-8)     # same form as stage A
    total = lam["label"] * out["label"]

    n_t = int(has_t.sum())
    zero = torch.zeros((), device=z.device)
    out["pred"] = out["latent"] = out["contrast"] = out["anchor"] = zero
    out["cos"] = out["con_acc"] = out["soft_frac"] = zero

    if n_t >= 1:
        zs, zt, sp = z[has_t].float(), zt_std[has_t], sel[has_t].float()
        tp = (t_pred[has_t].float() - BG_MEAN) / BG_STD          # teacher eV -> normalised units
        if lam["pred"] > 0 and tp.dim() == 2 and pred_mode in ("missing_raw", "missing_anchored"):
            sa = model.last_all_heads[has_t].float()            # [n, 3] student heads
            miss = soft["miss"][has_t].clone()                   # [n, 3] composition lacks a real tier-k label
            target = tp.clone()                                  # normalised teacher predictions
            if pred_mode == "missing_anchored":
                anc = soft["anchor"][has_t].float()              # eV, NaN = no real Tier-1 label
                ok = torch.isfinite(anc)
                anc_n = (torch.nan_to_num(anc) - BG_MEAN) / BG_STD
                # tier k soft label = real Tier-1 level + teacher's fidelity shift (normalised units)
                target[:, 1:] = anc_n.unsqueeze(1) + (tp[:, 1:] - tp[:, :1])
                miss[:, 1:] &= ok.unsqueeze(1)
            per = F.smooth_l1_loss(sa, target, beta=HUBER_BETA, reduction="none")
            wk = (tier_w * soft["w"]).view(1, 3) * miss.float()
            denom = tier_w[tier].sum().clamp_min(1e-8)          # same denominator as L_label
            out["pred"] = (per * wk).sum() / denom
            out["soft_frac"] = miss.float().mean().detach()
            total = total + lam["pred"] * out["pred"]
        elif lam["pred"] > 0 and tp.dim() == 2:
            sa = model.last_all_heads[has_t].float()            # [n, 3] student heads
            per = F.smooth_l1_loss(sa, tp, beta=HUBER_BETA, reduction="none")
            wh = tier_w.view(1, 3).expand_as(per)               # same 1:2:4 tier weights per head
            out["pred"] = (per * wh).sum() / wh.sum()
            total = total + lam["pred"] * out["pred"]
        elif lam["pred"] > 0:
            # Tier index 0 == Tier 1 (semilocal).  The tier-blind teacher is only
            # a valid soft target for those rows.
            pm = (tier[has_t] == 0) if pred_tier1_only else torch.ones_like(sp, dtype=torch.bool)
            if pm.any():
                out["pred"] = F.smooth_l1_loss(sp[pm], tp[pm], beta=HUBER_BETA)
                total = total + lam["pred"] * out["pred"]
        zp = model.latent_proj(zs).float()
        cos = F.cosine_similarity(zp, zt, dim=-1)
        out["cos"] = cos.mean().detach()
        if lam["latent"] > 0:
            out["latent"] = F.smooth_l1_loss(zp, zt) + (1 - cos).mean()
            total = total + lam["latent"] * out["latent"]
        if lam["contrast"] > 0 and n_t >= 2:
            s = F.normalize(model.con_s(zs).float(), dim=-1)
            t = F.normalize(model.con_t(zt).float(), dim=-1)
            logits = model.logit_scale.exp().clamp(max=100.0) * (s @ t.T)
            cid = comp[has_t]
            same = cid[:, None] == cid[None, :]
            eye = torch.eye(n_t, dtype=torch.bool, device=z.device)
            logits = logits.masked_fill(same & ~eye, -1e9)   # same composition != negative
            lab = torch.arange(n_t, device=z.device)
            out["contrast"] = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
            out["con_acc"] = (logits.argmax(1) == lab).float().mean().detach()
            total = total + lam["contrast"] * out["contrast"]
    if lam.get("anchor", 0) > 0 and z_ref is not None:
        nt = ~has_t
        if nt.any():
            out["anchor"] = F.mse_loss(z[nt].float(), z_ref[nt].float())
            total = total + lam["anchor"] * out["anchor"]
    out["total"] = total
    return out


# =====================================================================
# METRICS
# =====================================================================
def regression_metrics(p, t):
    p, t = np.asarray(p, np.float64), np.asarray(t, np.float64)
    if len(p) == 0:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "bias": float("nan")}
    e = p - t
    ss_tot = np.sum((t - t.mean()) ** 2)
    return {"n": int(len(t)), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "r2": float(1 - np.sum(e ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
            "bias": float(e.mean())}


def fmt(m):
    return f"N={m['n']:,} MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} R2={m['r2']:.4f} bias={m['bias']:+.4f}"


@torch.no_grad()
def evaluate(model, loader, zt_std, collect=False):
    model.eval()
    P, Y, T, H, C, COMP = [], [], [], [], [], []
    for batch in loader:
        elem, frac, mask, y, tier, comp, tidx = [b.to(DEVICE, non_blocking=True) for b in batch]
        with torch.cuda.amp.autocast(enabled=USE_AMP and DEVICE.type == "cuda", dtype=torch.float16):
            z, sel = model(elem, frac, mask, tier)
        has = tidx >= 0
        cos = torch.full((len(y),), float("nan"), device=DEVICE)
        if has.any():
            zp = model.latent_proj(z[has].float()).float()
            cos[has] = F.cosine_similarity(zp, zt_std[tidx[has]], dim=-1)
        P.append((sel.float() * BG_STD + BG_MEAN).cpu())        # normalised -> eV
        Y.append(y.cpu()); T.append(tier.cpu())
        H.append(has.cpu()); C.append(cos.cpu()); COMP.append(comp.cpu())
    P, Y, T, H, C = [torch.cat(x).numpy() for x in (P, Y, T, H, C)]
    res = {"all": regression_metrics(P, Y),
           "overlap": regression_metrics(P[H], Y[H]),
           "non_overlap": regression_metrics(P[~H], Y[~H]),
           "per_tier": {f"TIER_{i+1}": regression_metrics(P[T == i], Y[T == i]) for i in range(3)},
           "latent_cosine": float(np.nanmean(C)) if H.any() else float("nan")}
    if collect:
        res["_raw"] = (P, Y, T, H)
    return res


@torch.no_grad()
def retrieval_metrics(model, dataset, zt_std, chunk=2048):
    """Composition -> structure retrieval among all unique overlap
    compositions of the split. Chance top-1 = 1/N. This is the cleanest
    single number showing the two embedding spaces were actually aligned."""
    model.eval()
    sub = Subset(dataset, dataset.unique_overlap_indices.tolist())
    loader = DataLoader(sub, batch_size=512, shuffle=False, collate_fn=collate, num_workers=0)
    S, Tt = [], []
    for batch in loader:
        elem, frac, mask, _, _, _, tidx = [b.to(DEVICE) for b in batch]
        z = model.student.encoder(elem, frac, mask)
        S.append(F.normalize(model.con_s(z.float()).float(), dim=-1))
        Tt.append(F.normalize(model.con_t(zt_std[tidx]).float(), dim=-1))
    S, Tt = torch.cat(S), torch.cat(Tt)
    N = len(S)
    ranks = []
    for i in range(0, N, chunk):
        sim = S[i:i + chunk] @ Tt.T
        diag = sim[torch.arange(len(sim)), torch.arange(i, i + len(sim))].unsqueeze(1)
        ranks.append((sim > diag).sum(1) + 1)
    r = torch.cat(ranks).float()
    return {"n": N, "top1": float((r <= 1).float().mean()), "top5": float((r <= 5).float().mean()),
            "top10": float((r <= 10).float().mean()), "mrr": float((1 / r).mean()),
            "median_rank": float(r.median()), "chance_top1": 1.0 / N}


# =====================================================================
# MAIN
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", choices=list(PRESETS), default="full")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--warmup_epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lam_pred", type=float, default=None)
    ap.add_argument("--lam_latent", type=float, default=None)
    ap.add_argument("--lam_contrast", type=float, default=None)
    ap.add_argument("--allow_extra_keys", action="store_true")
    ap.add_argument("--baseline_tol", type=float, default=0.02,
                    help="max allowed |baseline val MAE - stage-A val MAE| in eV before the run aborts")
    ap.add_argument("--skip_baseline_check", action="store_true")
    ap.add_argument("--select_on", choices=["overall", "macro_tier", "guarded"], default=None,
                    help="checkpoint selection on validation: overall val MAE (Tier-1 dominated); macro_tier = "
                         "mean of the three per-tier val MAEs; guarded = macro_tier + guard_weight x how much the "
                         "no-structure (non-overlap) val MAE got WORSE than before alignment. Default: macro_tier "
                         "with the fidelity-aware teacher, else overall")
    ap.add_argument("--guard_weight", type=float, default=2.0,
                    help="penalty per eV of non-overlap val MAE above its pre-alignment value (select_on guarded)")
    ap.add_argument("--pred_mode", choices=["auto", "tier1", "all_heads", "missing_raw", "missing_anchored"],
                    default="auto",
                    help="how L_pred uses the teacher's predictions (see compute_losses). auto = v4 behaviour "
                         "(all_heads for the fidelity-aware teacher, tier1 for the old teacher)")
    ap.add_argument("--pred_cap", type=float, default=1.0,
                    help="missing_* modes: total soft-label weight of each tier = pred_cap x its real-label weight")
    ap.add_argument("--lam_anchor", type=float, default=0.0,
                    help="keep embeddings of compositions WITHOUT a structure close to the stage-A student "
                         "(0 = off). Costs one extra frozen forward pass per batch")
    ap.add_argument("--pred_by_tier", action=argparse.BooleanOptionalAction, default=None,
                    help="L_pred matches all three student tier heads to the teacher's three tier heads "
                         "(default: on when the teacher packs contain teacher_pred_by_tier, i.e. the "
                         "fidelity-aware teacher)")
    ap.add_argument("--pred_tier1_only", action=argparse.BooleanOptionalAction, default=True,
                    help="apply L_pred only to Tier-1 overlap rows (default: on; "
                         "use --no-pred_tier1_only for the v1 behaviour)")
    args = ap.parse_args()

    set_seed(args.seed)
    ll, lp, lz, lc = PRESETS[args.ablation]
    lam = {"label": ll,
           "pred": args.lam_pred if args.lam_pred is not None else lp,
           "latent": args.lam_latent if args.lam_latent is not None else lz,
           "contrast": args.lam_contrast if args.lam_contrast is not None else lc}
    use_align = (lam["pred"] + lam["latent"] + lam["contrast"]) > 0
    _pk = torch.load(os.path.join(TEACHER_EMB_DIR, "teacher_embeddings_train.pt"), map_location="cpu",
                     weights_only=False)
    has_by_tier = "teacher_pred_by_tier" in _pk
    del _pk
    if args.pred_by_tier is None:
        args.pred_by_tier = has_by_tier
    if args.pred_by_tier and not has_by_tier:
        sys.exit("--pred_by_tier needs packs with teacher_pred_by_tier (fidelity-aware teacher)")
    if args.select_on is None:
        args.select_on = "macro_tier" if args.pred_by_tier else "overall"
    if args.pred_mode == "auto":
        args.pred_mode = "all_heads" if args.pred_by_tier else "tier1"
    if args.pred_mode in ("all_heads", "missing_raw", "missing_anchored") and not has_by_tier:
        sys.exit(f"--pred_mode {args.pred_mode} needs the fidelity-aware teacher packs (teacher_pred_by_tier)")
    if args.pred_mode in ("all_heads", "missing_raw", "missing_anchored"):
        args.pred_by_tier = True
    if args.pred_mode == "tier1":
        args.pred_by_tier, args.pred_tier1_only = False, True
    if args.pred_by_tier:
        args.pred_tier1_only = False          # tier-matched teacher targets are valid on every tier
    lam["anchor"] = args.lam_anchor
    if lam["pred"] > 0:
        mask_tag = {"all_heads": "_tierpred", "missing_raw": "_mpred", "missing_anchored": "_apred",
                    "tier1": "_t1pred"}[args.pred_mode]
    else:
        mask_tag = ""
    run_name = args.run_name or f"{args.ablation}{mask_tag}{TEACHER_TAG}_s{args.seed}"
    out_dir = os.path.join(ALIGN_ROOT, run_name)
    os.makedirs(out_dir, exist_ok=True)

    t_start = time.time()
    print("=" * 90)
    print(f"ALIGNMENT RUN '{run_name}'  lambdas={lam}  seed={args.seed}  "
          f"pred_mode={args.pred_mode} pred_cap={args.pred_cap} select_on={args.select_on}")
    print(f"device={DEVICE}  batch={args.batch_size}  epochs={args.epochs} (warm-up {args.warmup_epochs})")
    print("=" * 90)

    try:
        # ---------- teacher packs ----------
        packs = {s: torch.load(os.path.join(TEACHER_EMB_DIR, f"teacher_embeddings_{s}.pt"),
                               map_location="cpu", weights_only=False) for s in ("train", "val", "test")}
        d_teacher = packs["train"]["z_struct"].shape[1]
        zmean = packs["train"]["z_struct"].mean(0, keepdim=True)
        zstd = packs["train"]["z_struct"].std(0, keepdim=True).clamp_min(1e-6)
        zt = {s: ((packs[s]["z_struct"] - zmean) / zstd).to(DEVICE) for s in packs}
        tp_key = "teacher_pred_by_tier" if args.pred_by_tier else "teacher_pred"
        tp = {s: packs[s][tp_key].float().to(DEVICE) for s in packs}
        print(f"[TEACHER] {TEACHER_EMB_DIR} | L_pred target: "
              f"{'all 3 student heads vs the 3 teacher tier heads, every row with a structure' if args.pred_by_tier else 'teacher_pred'}")
        print(f"[TEACHER] embedding dim {d_teacher}; compositions "
              f"train/val/test = {[len(packs[s]['composition_ids']) for s in ('train','val','test')]}")

        # composition leakage guard across splits (teacher side)
        sets = {s: set(packs[s]["composition_ids"]) for s in packs}
        assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) \
            and not (sets["val"] & sets["test"]), "TEACHER EMBEDDINGS LEAK ACROSS SPLITS"

        # ---------- student + data ----------
        student, d_model = build_student_from_checkpoint(args.allow_extra_keys)
        parse_cache = load_parse_cache()
        ds = {s: AlignmentDataset(s, packs[s], parse_cache) for s in ("train", "val", "test")}
        with open(PARSE_CACHE, "wb") as f:
            pickle.dump(parse_cache, f)

        ctr = {s: set(ds[s].df[COMPOSITION_COLUMN].astype(str)) for s in ds}
        assert not (ctr["train"] & ctr["val"]) and not (ctr["train"] & ctr["test"]) \
            and not (ctr["val"] & ctr["test"]), "MASTER SPLITS LEAK ACROSS EACH OTHER"
        print("[CHECK] master and teacher splits are composition-disjoint: PASS")

        loaders = {
            "train": DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True, collate_fn=collate,
                                num_workers=2, pin_memory=True, persistent_workers=True, drop_last=True),
            "val": DataLoader(ds["val"], batch_size=1024, shuffle=False, collate_fn=collate,
                              num_workers=2, pin_memory=True, persistent_workers=True),
            "test": DataLoader(ds["test"], batch_size=1024, shuffle=False, collate_fn=collate,
                               num_workers=2, pin_memory=True, persistent_workers=True),
        }

        # ---- soft-label bookkeeping (missing_* modes): which tiers each TRAIN composition really has,
        #      its real Tier-1 level, and per-tier weights so soft labels cannot swamp real ones ----
        soft_t = None
        if lam["pred"] > 0 and args.pred_mode in ("missing_raw", "missing_anchored"):
            dtr = ds["train"]
            n_comp = int(dtr.comp_int.max()) + 1
            has_real = np.zeros((n_comp, 3), bool)
            has_real[dtr.comp_int, dtr.tier] = True
            t1 = dtr.tier == 0
            s1 = np.bincount(dtr.comp_int[t1], weights=dtr.target[t1], minlength=n_comp)
            c1 = np.bincount(dtr.comp_int[t1], minlength=n_comp)
            anchor = np.where(c1 > 0, s1 / np.maximum(c1, 1), np.nan)
            miss_rows = ~has_real[dtr.comp_int] & dtr.has_teacher[:, None]
            if args.pred_mode == "missing_anchored":
                miss_rows[:, 1:] &= np.isfinite(anchor[dtr.comp_int])[:, None]
            n_real = np.array([(dtr.tier == k).sum() for k in range(3)], float)
            n_soft = miss_rows.sum(0).astype(float)
            w_soft = np.where(n_soft > 0, args.pred_cap * n_real / np.maximum(n_soft, 1), 0.0)
            print("[SOFT LABELS] mode", args.pred_mode, "| cap", args.pred_cap)
            for k in range(3):
                print(f"   Tier {k+1}: real-label rows {int(n_real[k]):,} | soft-label rows {int(n_soft[k]):,} "
                      f"| weight per soft row {w_soft[k]:.4f} (x tier weight {TIER_LOSS_WEIGHTS[k]})")
            soft_t = {"miss": torch.tensor(~has_real, device=DEVICE),
                      "anchor": torch.tensor(anchor, dtype=torch.float32, device=DEVICE),
                      "w": torch.tensor(w_soft, dtype=torch.float32, device=DEVICE)}
            run_soft = {"n_real": n_real.tolist(), "n_soft": n_soft.tolist(), "w_soft": w_soft.tolist()}
            # ---- soft-label quality check on VALIDATION compositions that DO have a real tier-k label:
            #      how close would the soft label have been?  (teacher and anchors are out-of-sample here)
            dv = ds["val"]
            tpv = packs["val"]["teacher_pred_by_tier"].numpy().astype(np.float64)
            nv = int(dv.comp_int.max()) + 1
            t1v = dv.tier == 0
            a1 = np.bincount(dv.comp_int[t1v], weights=dv.target[t1v], minlength=nv)
            a1 = np.where(np.bincount(dv.comp_int[t1v], minlength=nv) > 0,
                          a1 / np.maximum(np.bincount(dv.comp_int[t1v], minlength=nv), 1), np.nan)
            quality = {}
            print("[SOFT LABELS] quality on validation rows that have a real label (MAE in eV):")
            for k in (1, 2):
                m = (dv.tier == k) & dv.has_teacher & np.isfinite(a1[dv.comp_int])
                if m.sum() == 0:
                    continue
                tt = tpv[dv.teacher_idx[m]]
                raw = tt[:, k]
                anch = a1[dv.comp_int[m]] + (tt[:, k] - tt[:, 0])
                y_true = dv.target[m]
                quality[f"TIER_{k+1}"] = {"n": int(m.sum()), "raw": float(np.mean(np.abs(raw - y_true))),
                                          "anchored": float(np.mean(np.abs(anch - y_true)))}
                q = quality[f"TIER_{k+1}"]
                print(f"   Tier {k+1} (n={q['n']:,}): raw teacher {q['raw']:.4f} | anchored "
                      f"(real Tier-1 + teacher shift) {q['anchored']:.4f}")
            run_soft["val_quality"] = quality
        else:
            run_soft = None

        model = AlignedStudent(student, d_model, d_teacher).to(DEVICE)
        ref_encoder = None
        if lam["anchor"] > 0:
            import copy
            ref_encoder = copy.deepcopy(model.student.encoder).eval()
            for p_ in ref_encoder.parameters():
                p_.requires_grad = False
        tier_w = torch.tensor(TIER_LOSS_WEIGHTS, device=DEVICE)
        scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP and DEVICE.type == "cuda")

        def freeze_student(flag):
            for p in model.student.parameters():
                p.requires_grad = not flag

        def make_optimizer(phase_b):
            groups = [{"params": model.proj_params(), "lr": LR_PROJ, "weight_decay": 0.0}]
            if phase_b:
                heads = [p for n, p in model.student.named_parameters() if not n.startswith("encoder.")]
                groups += [{"params": model.student.encoder.parameters(), "lr": LR_ENCODER,
                            "weight_decay": WEIGHT_DECAY},
                           {"params": heads, "lr": LR_HEADS, "weight_decay": WEIGHT_DECAY}]
            return torch.optim.AdamW(groups)

        # Phase A warm-up only when latent/contrastive losses are active —
        # those are the only losses that flow through projection heads
        # (the only trainable params in Phase A).  pred/label losses flow
        # through frozen student heads and produce no grad_fn.
        warm = args.warmup_epochs if (lam["latent"] + lam["contrast"]) > 0 else 0
        best_score, best_epoch, bad = float("inf"), None, 0
        history = []
        run_cfg = {"run_name": run_name, "lambdas": lam, "seed": args.seed, "epochs": args.epochs,
                   "pred_tier1_only": bool(args.pred_tier1_only), "pred_by_tier": bool(args.pred_by_tier),
                   "teacher_tag": TEACHER_TAG, "select_on": args.select_on, "script_version": "v5",
                   "pred_mode": args.pred_mode, "pred_cap": args.pred_cap, "soft_labels": run_soft,
                   "lam_anchor": args.lam_anchor, "guard_weight": args.guard_weight,
                   "bandgap_stats": {"mean": BG_MEAN, "std": BG_STD},
                   "input_encoding": {"formula_column": FORMULA_COLUMN, "max_elements": MAX_ELEMENTS,
                                      "element_order": "alphabetical", "norm_first": True},
                   "warmup_epochs": warm, "batch_size": args.batch_size, "d_model": d_model,
                   "d_teacher": d_teacher, "lr": {"encoder": LR_ENCODER, "heads": LR_HEADS, "proj": LR_PROJ},
                   "tier_weights": TIER_LOSS_WEIGHTS, "select_align_weight": SELECT_ALIGN_WEIGHT,
                   "student_ckpt": STUDENT_CKPT, "teacher_emb_dir": TEACHER_EMB_DIR,
                   "timestamp": datetime.now().isoformat()}
        json.dump(run_cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)

        optimizer, scheduler = None, None
        # baseline: where does the pretrained student start?
        base = evaluate(model, loaders["val"], zt["val"])
        print(f"[BASELINE before alignment] val all: {fmt(base['all'])}")
        print(f"                            overlap: {fmt(base['overlap'])}")
        print(f"                            non-overlap: {fmt(base['non_overlap'])}")
        expected, source = stageA_reference_val_mae()
        got = base["all"]["mae"]
        if expected is not None:
            ok = abs(got - expected) <= args.baseline_tol
            print(f"[SELF-CHECK] baseline val MAE {got:.4f} eV vs stage-A val MAE {expected:.4f} eV "
                  f"({source}) -> {'PASS' if ok else 'FAIL'}")
        else:
            ok = got < 0.40
            print(f"[SELF-CHECK] no stage-A reference for checkpoint epoch {STUDENT_EPOCH}; baseline val MAE "
                  f"{got:.4f} eV (expected well below 0.40) -> {'PASS' if ok else 'FAIL'}")
        if not ok and not args.skip_baseline_check:
            raise SystemExit("ABORT: the pretrained student is not being reproduced -- the input encoding, "
                             "architecture or normalisation still differs from stage A. "
                             "Run diagnose_student_baseline.py and send the output.")
        run_cfg["baseline_val_mae"] = got
        run_cfg["stageA_val_mae"] = expected
        json.dump(run_cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)

        for epoch in range(1, args.epochs + 1):
            phase_b = epoch > warm
            if epoch == 1 or epoch == warm + 1:
                freeze_student(not phase_b)
                optimizer = make_optimizer(phase_b)
                if phase_b:
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=max(1, args.epochs - warm), eta_min=1e-6)
                print(f"\n>>> {'PHASE B (full fine-tune)' if phase_b else 'PHASE A (projections only)'}")

            model.train()
            if not phase_b:
                model.student.eval()      # frozen encoder: no dropout noise in warm-up
            t0 = time.time()
            agg = {k: 0.0 for k in ("total", "label", "pred", "latent", "contrast", "anchor", "cos", "con_acc")}
            nb = 0
            for bi, batch in enumerate(loaders["train"], 1):
                elem, frac, mask, y, tier, comp, tidx = [b.to(DEVICE, non_blocking=True) for b in batch]
                has = tidx >= 0
                zt_b = torch.zeros(len(y), d_teacher, device=DEVICE)
                tp_b = torch.zeros((len(y), 3) if args.pred_by_tier else (len(y),), device=DEVICE)
                if has.any():
                    zt_b[has] = zt["train"][tidx[has]]
                    tp_b[has] = tp["train"][tidx[has]]

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=USE_AMP and DEVICE.type == "cuda", dtype=torch.float16):
                    z, sel = model(elem, frac, mask, tier)
                    z_ref = None
                    if ref_encoder is not None and (~has).any():
                        with torch.no_grad():
                            z_ref = ref_encoder(elem, frac, mask)
                soft_b = None
                if soft_t is not None:
                    soft_b = {"miss": soft_t["miss"][comp], "anchor": soft_t["anchor"][comp], "w": soft_t["w"]}
                L = compute_losses(model, z, sel, y, tier, comp, has, zt_b, tp_b, lam, tier_w,
                                   pred_tier1_only=args.pred_tier1_only, pred_mode=args.pred_mode,
                                   soft=soft_b, z_ref=z_ref)
                scaler.scale(L["total"]).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], GRAD_CLIP)
                scaler.step(optimizer); scaler.update()
                with torch.no_grad():
                    model.logit_scale.clamp_(0, math.log(100))
                for k in agg:
                    agg[k] += float(L[k])
                nb += 1
                if bi % 200 == 0:
                    print(f"  ep{epoch} batch {bi}/{len(loaders['train'])} total={float(L['total']):.4f} "
                          f"label={float(L['label']):.4f} lat={float(L['latent']):.4f} "
                          f"con={float(L['contrast']):.4f} pred={float(L['pred']):.4f} "
                          f"anc={float(L['anchor']):.4f} cos={float(L['cos']):.3f} "
                          f"cacc={float(L['con_acc']):.3f}")
            if scheduler is not None and phase_b:
                scheduler.step()
            agg = {k: v / max(nb, 1) for k, v in agg.items()}

            val = evaluate(model, loaders["val"], zt["val"])
            ret = retrieval_metrics(model, ds["val"], zt["val"]) if use_align else {}
            cos_v = val["latent_cosine"]
            macro = float(np.nanmean([v["mae"] for v in val["per_tier"].values() if v.get("n", 1)]))
            if args.select_on == "macro_tier":     # every tier counts equally (Tier 1 is ~94 % of rows)
                base_err = macro
            elif args.select_on == "guarded":      # tiers + no regression on compositions without a structure
                base_err = macro + args.guard_weight * max(0.0, val["non_overlap"]["mae"] - base["non_overlap"]["mae"])
            else:
                base_err = val["all"]["mae"]
            score = base_err + (SELECT_ALIGN_WEIGHT * (1 - cos_v) if use_align and not np.isnan(cos_v) else 0)

            print(f"\nEPOCH {epoch}/{args.epochs} [{time.time()-t0:.0f}s] "
                  f"train: total={agg['total']:.4f} label={agg['label']:.4f} lat={agg['latent']:.4f} "
                  f"con={agg['contrast']:.4f} pred={agg['pred']:.4f} anc={agg['anchor']:.4f}")
            print(f"  VAL all        : {fmt(val['all'])}")
            print(f"  VAL overlap    : {fmt(val['overlap'])}")
            print(f"  VAL non-overlap: {fmt(val['non_overlap'])}")
            for tn, m in val["per_tier"].items():
                print(f"  VAL {tn}: {fmt(m)}")
            if ret:
                print(f"  VAL latent cos={cos_v:.4f} | retrieval top1={ret['top1']:.4f} "
                      f"(chance {ret['chance_top1']:.5f}) top5={ret['top5']:.4f} MRR={ret['mrr']:.4f} "
                      f"median rank={ret['median_rank']:.0f}/{ret['n']}")
            print(f"  selection score={score:.5f}")

            row = {"epoch": epoch, "phase": "B" if phase_b else "A",
                   **{f"train_{k}": v for k, v in agg.items()},
                   "val_mae_all": val["all"]["mae"], "val_mae_overlap": val["overlap"]["mae"],
                   "val_mae_nonoverlap": val["non_overlap"]["mae"], "val_r2_all": val["all"]["r2"],
                   "val_latent_cos": cos_v, "score": score, "logit_scale": float(model.logit_scale.exp()),
                   "epoch_seconds": time.time() - t0}
            for tn, m in val["per_tier"].items():
                row[f"val_mae_{tn.lower()}"] = m["mae"]
            for k, v in ret.items():
                row[f"val_ret_{k}"] = v
            history.append(row)
            pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

            if phase_b or warm == 0:   # don't select a checkpoint from the frozen warm-up
                if score < best_score:
                    best_score, best_epoch, bad = score, epoch, 0
                    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                                "student_state_dict": model.student.state_dict(),
                                "zmean": zmean, "zstd": zstd, "score": score,
                                "bandgap_stats": {"mean": BG_MEAN, "std": BG_STD},
                                "val": {k: val[k] for k in ("all", "overlap", "non_overlap", "per_tier")},
                                "config": run_cfg}, os.path.join(out_dir, "best.pt"))
                    print(f"  >>> NEW BEST (epoch {epoch})")
                else:
                    bad += 1
                    print(f"  no improvement {bad}/{PATIENCE}")
                    if bad >= PATIENCE:
                        print("EARLY STOPPING")
                        break

        # ---------- final test (touched once) ----------
        print("\n" + "=" * 90 + "\nFINAL TEST with best checkpoint\n" + "=" * 90)
        ck = torch.load(os.path.join(out_dir, "best.pt"), map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        val_best = evaluate(model, loaders["val"], zt["val"], collect=True)
        Pv, Yv, Tv, Hv = val_best.pop("_raw")
        pd.DataFrame({"composition_group_id": ds["val"].df[COMPOSITION_COLUMN].values,
                      "tier": [f"TIER_{t+1}" for t in Tv], "has_teacher": Hv,
                      "target": Yv, "pred": Pv, "abs_err": np.abs(Pv - Yv)}
                     ).to_csv(os.path.join(out_dir, "val_predictions.csv"), index=False)
        test = evaluate(model, loaders["test"], zt["test"], collect=True)
        ret_t = retrieval_metrics(model, ds["test"], zt["test"]) if use_align else {}
        print(f"best epoch {ck['epoch']}")
        print(f"TEST all        : {fmt(test['all'])}")
        print(f"TEST overlap    : {fmt(test['overlap'])}")
        print(f"TEST non-overlap: {fmt(test['non_overlap'])}")
        for tn, m in test["per_tier"].items():
            print(f"TEST {tn}: {fmt(m)}")
        if ret_t:
            print(f"TEST latent cos={test['latent_cosine']:.4f} retrieval {ret_t}")

        P, Y, T, H = test.pop("_raw")
        pd.DataFrame({"composition_group_id": ds["test"].df[COMPOSITION_COLUMN].values,
                      "tier": [f"TIER_{t+1}" for t in T], "has_teacher": H,
                      "target": Y, "pred": P, "abs_err": np.abs(P - Y)}
                     ).to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)
        json.dump({"run": run_cfg, "best_epoch": ck["epoch"],
                   "baseline_val": {k: base[k] for k in ("all", "overlap", "non_overlap", "per_tier")},
                   "val_at_best": val_best, "best_score": float(ck["score"]),
                   "test": test, "test_retrieval": ret_t,
                   "runtime_s": time.time() - t_start}, open(os.path.join(out_dir, "results.json"), "w"), indent=2)
        torch.save({"student_state_dict": model.student.state_dict(),
                    "model_state_dict": model.state_dict(), "config": run_cfg,
                    "bandgap_stats": {"mean": BG_MEAN, "std": BG_STD}},
                   os.path.join(out_dir, "final_aligned_crabnet.pt"))
        print(f"\nSaved everything to {out_dir}")

    except Exception:
        raise


if __name__ == "__main__":
    main()
