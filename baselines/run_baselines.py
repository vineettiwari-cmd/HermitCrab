#!/usr/bin/env python3
"""
BASELINES on exactly our splits, rows and per-tier metrics.

Every baseline is trained on student_train.csv, early-stopped / tuned on student_val.csv and scored once
on student_test.csv, with the SAME rows in the SAME order as step 2. Each writes val_predictions.csv and
test_predictions.csv in the step-2 format, so compare_runs.py can pair any baseline with any
distillation run row by row (paired bootstrap CIs).

Composition-only baselines from the literature
----------------------------------------------
  dummy_tiermean      per-tier training mean                                   (Matbench "Dummy"; Dunn 2020 npj)
  magpie_gbm_fid      Magpie features + gradient boosting, tier as a feature   (Ward 2016 npj features;
                                                                                fidelity-as-input as in Chen 2021 Nat Comput Sci)
  magpie_gbm_single   Magpie + gradient boosting, one model per tier trained ONLY on that tier (single-fidelity)
  magpie_rf_fid       Magpie + random forest, tier as a feature                (Ward 2016 npj)
  elemnet_mf          ElemNet deep MLP on element fractions, 3 tier heads      (Jha 2018 Sci Rep)
  roost_mf            Roost-style message passing on the stoichiometry graph, 3 tier heads  (Goodall & Lee 2020 Nat Commun;
                      re-implementation with learned element embeddings)
  transfer_elemnet    ElemNet pre-trained on Tier 1, fine-tuned per tier       (Jha 2019 Nat Commun, cross-fidelity transfer)
  delta_gbm           Tier-1 model + learned correction per higher tier        (Delta-ML, Ramakrishnan 2015 JCTC)
  ar1_gp              Kennedy-O'Hagan / AR1 co-kriging: y_k = rho*f_low + GP   (Pilania 2017 Comput Mater Sci,
                      multi-fidelity bandgaps; GP fitted on a subsample)
  crabnet_stageA      our stage-A multi-fidelity CrabNet (Wang 2021 npj), no distillation
Optional, if installed:
  modnet_fid          MODNet with matminer features + tier feature           (De Breuck 2021 npj) -- `pip install modnet`

Distillation baselines (KD / FitNets / CRD) are step-2 runs: see run_distill_baselines.sh.
Text/LLM baselines incl. Rubtsov et al. imKT: see ../rubtsov/.

Usage (from ~/material_discovery_gnn/scripts, alignn_train active):
    python3 ../baselines/run_baselines.py --models all
    python3 ../baselines/run_baselines.py --models magpie_gbm_fid elemnet_mf --seeds 42 43 44
Outputs: ~/material_discovery_gnn/models/baselines/<model>_s<seed>/ and models/baselines/SUMMARY.md
"""
import os
import sys
import json
import time
import math
import copy
import argparse
import importlib.util
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ALL_MODELS = ["dummy_tiermean", "magpie_gbm_fid", "magpie_gbm_single", "magpie_rf_fid", "elemnet_mf", "roost_mf",
              "transfer_elemnet", "delta_gbm", "ar1_gp", "crabnet_stageA", "modnet_fid"]
TIER_W = np.array([1.0, 2.0, 4.0])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# data (identical rows and order to step 2)
# =============================================================================
def find_scripts_dir(cli):
    for c in [cli, os.getcwd(), os.path.expanduser("~/material_discovery_gnn/scripts")]:
        if c and os.path.exists(os.path.join(c, "step2_align_crabnet_to_alignn.py")):
            return os.path.abspath(c)
    sys.exit("cannot find step2_align_crabnet_to_alignn.py; run from scripts/ or pass --scripts_dir")


def load_step2(d):
    spec = importlib.util.spec_from_file_location("s2", os.path.join(d, "step2_align_crabnet_to_alignn.py"))
    s2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2)
    return s2


class Data:
    def __init__(self, s2):
        self.s2 = s2
        # stage-A normalisation + formula parsing exactly as step 2
        self.student, _ = s2.build_student_from_checkpoint(allow_extra_keys=True)
        # the teacher pack only marks which rows have a structure (has_teacher); baselines never use it
        cands = [os.environ.get("TEACHER_EMB_DIR"), os.path.join(s2.ALIGN_ROOT, "teacher_embeddings_alignn_fidelity"),
                 s2.TEACHER_EMB_DIR, os.path.join(s2.ALIGN_ROOT, "teacher_embeddings")]
        emb = next((c for c in cands if c and os.path.exists(os.path.join(c, "teacher_embeddings_test.pt"))), None)
        if emb is None:
            sys.exit(f"no teacher embedding packs found in {s2.ALIGN_ROOT} (needed only for the with/without-structure split)")
        print(f"[data] with/without-structure split taken from {emb}")
        packs = {sp: torch.load(os.path.join(emb, f"teacher_embeddings_{sp}.pt"),
                                map_location="cpu", weights_only=False) for sp in ("train", "val", "test")}
        cache = s2.load_parse_cache()
        self.ds = {sp: s2.AlignmentDataset(sp, packs[sp], cache) for sp in ("train", "val", "test")}
        self.mean, self.std = s2.BG_MEAN, s2.BG_STD

    def y(self, sp):
        return self.ds[sp].target.astype(np.float64)

    def tier(self, sp):
        return self.ds[sp].tier.astype(int)

    def formulas(self, sp):
        return self.ds[sp].df[self.s2.FORMULA_COLUMN].astype(str).values

    def fractions(self, sp):
        d = self.ds[sp]
        X = np.zeros((len(d.target), self.s2.VOCAB_SIZE), np.float32)
        rows = np.repeat(np.arange(len(d.target)), d.elem.shape[1])
        X[rows, d.elem.reshape(-1)] = d.frac.reshape(-1) * d.mask.reshape(-1)
        X[:, 0] = 0.0                                     # padding index
        return X


# =============================================================================
# Magpie features (matminer), cached per unique formula
# =============================================================================
_FEATS = None


def _init_feat():
    global _FEATS
    import warnings
    warnings.filterwarnings("ignore")
    from matminer.featurizers.composition import ElementProperty, Stoichiometry, ValenceOrbital, IonProperty
    _FEATS = [Stoichiometry(), ElementProperty.from_preset("magpie"), ValenceOrbital(props=["frac"]),
              IonProperty(fast=True)]


def _feat_one(f):
    from pymatgen.core import Composition
    try:
        c = Composition(f)
        v = []
        for fz in _FEATS:
            v += list(fz.featurize(c))
        return np.asarray(v, np.float32)
    except Exception:
        return None


def magpie_features(data, out_root, workers):
    path = os.path.join(out_root, "_features_magpie.pkl")
    uniq = sorted(set(np.concatenate([data.formulas(sp) for sp in ("train", "val", "test")])))
    feats = pd.read_pickle(path) if os.path.exists(path) else {}
    todo = [f for f in uniq if f not in feats]
    if todo:
        try:
            import matminer  # noqa: F401
        except ImportError:
            sys.exit("matminer is needed for the Magpie baselines:  pip install matminer")
        print(f"[magpie] featurising {len(todo):,} compositions with {workers} workers ...")
        t0 = time.time()
        with mp.get_context("fork").Pool(workers, initializer=_init_feat) as pool:
            for k, (f, v) in enumerate(zip(todo, pool.imap(_feat_one, todo, chunksize=256)), 1):
                feats[f] = v
                if k % 20000 == 0:
                    print(f"   {k:,}/{len(todo):,} ({time.time() - t0:.0f}s)")
        pd.to_pickle(feats, path)
    dim = next(len(v) for v in feats.values() if v is not None)
    out = {}
    for sp in ("train", "val", "test"):
        X = np.stack([feats[f] if feats[f] is not None else np.full(dim, np.nan, np.float32)
                      for f in data.formulas(sp)])
        out[sp] = X
    med = np.nanmedian(out["train"], 0)
    for sp in out:                                          # impute rare failures with the train median
        bad = ~np.isfinite(out[sp])
        out[sp][bad] = np.take(med, np.where(bad)[1])
    print(f"[magpie] {dim} features")
    return out


def onehot(t):
    o = np.zeros((len(t), 3), np.float32)
    o[np.arange(len(t)), t] = 1
    return o


# =============================================================================
# metrics / output
# =============================================================================
def per_tier(p, y, t):
    r = {"all": float(np.mean(np.abs(p - y)))}
    for k in range(3):
        m = t == k
        r[f"TIER_{k + 1}"] = float(np.mean(np.abs(p[m] - y[m]))) if m.any() else float("nan")
    r["macro"] = float(np.nanmean([r[f"TIER_{k}"] for k in (1, 2, 3)]))
    return r


def save(name, seed, data, pred, out_root, extra=None):
    d = os.path.join(out_root, f"{name}_s{seed}")
    os.makedirs(d, exist_ok=True)
    res = {"model": name, "seed": seed}
    for sp in ("val", "test"):
        p = np.asarray(pred[sp], float)
        if not np.all(np.isfinite(p)) or np.std(p) < 1e-6:
            sys.exit(f"[{name} s{seed}] predictions on {sp} are constant or not finite (std {np.nanstd(p):.2e}): "
                     f"model collapsed; NOT saved")
    for sp in ("val", "test"):
        ds = data.ds[sp]
        p, y, t = pred[sp], data.y(sp), data.tier(sp)
        pd.DataFrame({"composition_group_id": ds.df[data.s2.COMPOSITION_COLUMN].values,
                      "tier": [f"TIER_{k + 1}" for k in t], "has_teacher": ds.has_teacher,
                      "target": y, "pred": p, "abs_err": np.abs(p - y)}
                     ).to_csv(os.path.join(d, f"{sp}_predictions.csv"), index=False)
        res[sp] = per_tier(p, y, t)
        h = ds.has_teacher
        res[sp]["with_structure"] = float(np.mean(np.abs(p[h] - y[h])))
        res[sp]["without_structure"] = float(np.mean(np.abs(p[~h] - y[~h])))
    if extra:
        res.update(extra)
    json.dump(res, open(os.path.join(d, "results.json"), "w"), indent=2)
    v, te = res["val"], res["test"]
    print(f"[{name} s{seed}] val macro {v['macro']:.4f} | TEST all {te['all']:.4f}  T1 {te['TIER_1']:.4f}  "
          f"T2 {te['TIER_2']:.4f}  T3 {te['TIER_3']:.4f}")


# =============================================================================
# tree / classical baselines
# =============================================================================
def m_dummy(data, seed, **_):
    y, t = data.y("train"), data.tier("train")
    mu = np.array([y[t == k].mean() for k in range(3)])
    return {sp: mu[data.tier(sp)] for sp in ("val", "test")}


def _hgb(seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    # squared error, NOT absolute_error: with >50 % exact zeros (metals) the L1 leaf medians stay at 0 and the
    # model collapses to a constant prediction (verified)
    return HistGradientBoostingRegressor(loss="squared_error", learning_rate=0.08, max_iter=2000,
                                         max_leaf_nodes=127, min_samples_leaf=20, l2_regularization=1e-3,
                                         early_stopping=True, validation_fraction=0.1, n_iter_no_change=50,
                                         random_state=seed)


def m_gbm_fid(data, seed, F_mag, **_):
    X = {sp: np.hstack([F_mag[sp], onehot(data.tier(sp))]) for sp in F_mag}
    w = TIER_W[data.tier("train")]
    m = _hgb(seed).fit(X["train"], data.y("train"), sample_weight=w)
    return {sp: m.predict(X[sp]) for sp in ("val", "test")}


def m_gbm_single(data, seed, F_mag, **_):
    out = {sp: np.zeros(len(data.y(sp))) for sp in ("val", "test")}
    for k in range(3):
        mt = data.tier("train") == k
        m = _hgb(seed).fit(F_mag["train"][mt], data.y("train")[mt])
        for sp in out:
            ms = data.tier(sp) == k
            out[sp][ms] = m.predict(F_mag[sp][ms])
    return out


def m_rf_fid(data, seed, F_mag, **_):
    from sklearn.ensemble import RandomForestRegressor
    X = {sp: np.hstack([F_mag[sp], onehot(data.tier(sp))]) for sp in F_mag}
    m = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.33, max_samples=0.3,
                              n_jobs=-1, random_state=seed)
    m.fit(X["train"], data.y("train"), sample_weight=TIER_W[data.tier("train")])
    return {sp: m.predict(X[sp]) for sp in ("val", "test")}


def m_delta(data, seed, F_mag, **_):
    """Delta-ML: Tier-1 model trained on Tier-1 rows, plus a correction model per higher tier."""
    t_tr = data.tier("train")
    m1 = _hgb(seed).fit(F_mag["train"][t_tr == 0], data.y("train")[t_tr == 0])
    base = {sp: m1.predict(F_mag[sp]) for sp in F_mag}
    out = {sp: base[sp].copy() for sp in ("val", "test")}
    for k in (1, 2):
        mt = t_tr == k
        Xd = np.hstack([F_mag["train"][mt], base["train"][mt, None]])
        md = _hgb(seed).fit(Xd, data.y("train")[mt] - base["train"][mt])
        for sp in out:
            ms = data.tier(sp) == k
            out[sp][ms] = base[sp][ms] + md.predict(np.hstack([F_mag[sp][ms], base[sp][ms, None]]))
    return out


def m_ar1_gp(data, seed, F_mag, n_max=3000, **_):
    """AR1 co-kriging (Kennedy & O'Hagan 2000; Pilania 2017 for bandgaps): y_k = rho_k * f_low + delta_k(x),
    delta_k a Gaussian process on PCA-reduced Magpie features, fitted on a subsample of tier-k rows."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    rng = np.random.default_rng(seed)
    t_tr = data.tier("train")
    m1 = _hgb(seed).fit(F_mag["train"][t_tr == 0], data.y("train")[t_tr == 0])
    f_low = {sp: m1.predict(F_mag[sp]) for sp in F_mag}
    sc = StandardScaler().fit(F_mag["train"])
    pca = PCA(n_components=20, random_state=seed).fit(sc.transform(F_mag["train"][rng.choice(len(t_tr), min(50000, len(t_tr)), replace=False)]))
    Z = {sp: pca.transform(sc.transform(F_mag[sp])) for sp in F_mag}
    out = {sp: f_low[sp].copy() for sp in ("val", "test")}
    for k in (1, 2):
        idx = np.where(t_tr == k)[0]
        if len(idx) > n_max:
            idx = rng.choice(idx, n_max, replace=False)
        y = data.y("train")[idx]
        x = f_low["train"][idx]
        rho = float(np.cov(x, y)[0, 1] / np.var(x)) if np.var(x) > 1e-8 else 1.0   # scale of the low-fidelity model
        rho = float(np.clip(rho, 0.0, 3.0)) if np.isfinite(rho) else 1.0
        kern = ConstantKernel(1.0) * RBF(length_scale=np.ones(Z["train"].shape[1]) * 3.0) + WhiteKernel(0.1)
        gp = GaussianProcessRegressor(kern, normalize_y=True, random_state=seed, n_restarts_optimizer=0)
        gp.fit(Z["train"][idx], y - rho * f_low["train"][idx])
        for sp in out:
            ms = data.tier(sp) == k
            if ms.any():
                out[sp][ms] = rho * f_low[sp][ms] + gp.predict(Z[sp][ms])
    return out


def m_modnet(data, seed, **_):
    try:
        from modnet.preprocessing import MODData  # noqa: F401
        from modnet.models import MODNetModel     # noqa: F401
    except ImportError:
        print("[modnet_fid] skipped: `pip install modnet` to include MODNet")
        return None
    sys.exit("[modnet_fid] MODNet is installed; its fit loop needs the MODData API of your version. "
             "Run magpie_gbm_fid instead or ask for a version-matched MODNet runner.")


# =============================================================================
# neural baselines (same tier-weighted Huber loss as the student, early stopping on val macro-tier MAE)
# =============================================================================
class ElemNet(nn.Module):
    """Jha et al. 2018: 17 fully connected layers 1024x4, 512x3, 256x3, 128x3, 64x2, 32 (ReLU, dropout)."""
    def __init__(self, d_in, n_out=3, p=0.2):
        super().__init__()
        dims = [1024] * 4 + [512] * 3 + [256] * 3 + [128] * 3 + [64] * 2 + [32]
        layers, prev = [], d_in
        for i, d in enumerate(dims):
            layers += [nn.Linear(prev, d), nn.ReLU()]
            if d >= 256 and i % 3 == 2:
                layers.append(nn.Dropout(p))
            prev = d
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, n_out)

    def forward(self, x, *_):
        return self.head(self.body(x))


class Roost(nn.Module):
    """Roost-style (Goodall & Lee 2020): elements of a composition form a fully connected graph; messages
    use soft attention weighted by the fractional amounts; a fraction-weighted attention pool gives the
    composition vector. Element embeddings are learned here (Roost uses matscholar-200 embeddings)."""
    def __init__(self, vocab, d=128, n_layers=3, n_heads=3, n_out=3):
        super().__init__()
        self.emb = nn.Embedding(vocab, d - 1, padding_idx=0)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleList([
                nn.ModuleList([nn.Sequential(nn.Linear(2 * d, 256), nn.SiLU(), nn.Linear(256, 1)) for _ in range(n_heads)]),
                nn.ModuleList([nn.Sequential(nn.Linear(2 * d, 256), nn.SiLU(), nn.Linear(256, d)) for _ in range(n_heads)])]))
        self.pool_gate = nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Linear(256, 1))
        self.pool_msg = nn.Sequential(nn.Linear(d, 256), nn.SiLU(), nn.Linear(256, d))
        self.out = nn.Sequential(nn.Linear(d, 512), nn.SiLU(), nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, n_out))

    def forward(self, _x, elem, frac, mask):
        h = torch.cat([self.emb(elem), frac.unsqueeze(-1)], -1)                # [B, E, d]
        m2 = mask.unsqueeze(1) & mask.unsqueeze(2)                              # [B, E, E]
        lw = torch.log(frac.clamp_min(1e-8)).unsqueeze(1)                       # weight of neighbour j
        for gates, msgs in self.layers:
            hi, hj = h.unsqueeze(2).expand(-1, -1, h.shape[1], -1), h.unsqueeze(1).expand(-1, h.shape[1], -1, -1)
            pair = torch.cat([hi, hj], -1)
            upd = 0
            for g, mm in zip(gates, msgs):
                a = (g(pair).squeeze(-1) + lw).masked_fill(~m2, -1e9)
                a = torch.softmax(a, -1).unsqueeze(-1)
                upd = upd + (a * mm(pair)).sum(2)
            h = h + upd / len(gates)
        g = (self.pool_gate(h).squeeze(-1) + torch.log(frac.clamp_min(1e-8))).masked_fill(~mask, -1e9)
        z = (torch.softmax(g, -1).unsqueeze(-1) * self.pool_msg(h)).sum(1)
        return self.out(z)


def train_net(model, data, seed, X, epochs, patience, lr, bs, tiers_train=(0, 1, 2), head_tiers=None, tag=""):
    """Generic trainer; model(x, elem, frac, mask) -> [B,3] normalised outputs; the row's own tier head is
    trained. Returns predictions in eV for val/test (rows of other tiers use their head too)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(DEVICE)
    mu, sd = data.mean, data.std
    tens = {}
    for sp in ("train", "val", "test"):
        d = data.ds[sp]
        tens[sp] = [torch.tensor(X[sp]) if X is not None else torch.zeros(len(d.target), 1),
                    torch.tensor(d.elem), torch.tensor(d.frac), torch.tensor(d.mask),
                    torch.tensor((d.target - mu) / sd, dtype=torch.float32), torch.tensor(d.tier)]
    tr_idx = np.where(np.isin(data.tier("train"), tiers_train))[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, patience // 3))
    tw = torch.tensor(TIER_W, dtype=torch.float32, device=DEVICE)
    best, best_state, bad = float("inf"), None, 0

    def predict(sp):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(tens[sp][0]), 4096):
                b = [x[i:i + 4096].to(DEVICE) for x in tens[sp][:4]]
                o = model(*b)
                t = tens[sp][5][i:i + 4096].to(DEVICE)
                if head_tiers is not None:
                    t = torch.full_like(t, head_tiers)
                out.append(o.gather(1, t.clamp_max(o.shape[1] - 1).unsqueeze(1)).squeeze(1).float().cpu())
        return torch.cat(out).numpy() * sd + mu

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), bs):
            b = torch.as_tensor(perm[i:i + bs])
            xb = [x[b].to(DEVICE) for x in tens["train"]]
            o = model(*xb[:4])
            t = xb[5] if head_tiers is None else torch.full_like(xb[5], head_tiers)
            p = o.gather(1, t.clamp_max(o.shape[1] - 1).unsqueeze(1)).squeeze(1)
            w = tw[xb[5]]
            loss = (F.smooth_l1_loss(p, xb[4], reduction="none") * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        pv = predict("val")
        tv = data.tier("val")
        sel = np.isin(tv, tiers_train)
        sc = per_tier(np.where(sel, pv, data.y("val")), data.y("val"), tv)["macro"] if sel.any() else 0
        sched.step(sc)
        if sc < best - 1e-5:
            best, best_state, bad = sc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if ep % 5 == 0 or ep == 1:
            print(f"   {tag} epoch {ep} val macro {sc:.4f} (best {best:.4f})")
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    return model, {sp: predict(sp) for sp in ("val", "test")}


def m_elemnet(data, seed, args, **_):
    X = {sp: data.fractions(sp) for sp in ("train", "val", "test")}
    _, p = train_net(ElemNet(X["train"].shape[1]), data, seed, X, args.epochs, args.patience, 1e-3, 512, tag="elemnet")
    return p


def m_roost(data, seed, args, **_):
    _, p = train_net(Roost(data.s2.VOCAB_SIZE), data, seed, None, args.epochs, args.patience, 5e-4, 256, tag="roost")
    return p


def m_transfer(data, seed, args, **_):
    """Jha 2019: pre-train on the large low-fidelity set, then fine-tune the whole net on each higher tier."""
    X = {sp: data.fractions(sp) for sp in ("train", "val", "test")}
    base, p1 = train_net(ElemNet(X["train"].shape[1], n_out=1), data, seed, X, args.epochs, args.patience, 1e-3, 512,
                         tiers_train=(0,), head_tiers=0, tag="transfer:pretrain T1")
    out = {sp: p1[sp].copy() for sp in p1}
    for k in (1, 2):
        ft = copy.deepcopy(base)
        _, pk = train_net(ft, data, seed, X, args.epochs, args.patience, 2e-4, 256, tiers_train=(k,), head_tiers=0,
                          tag=f"transfer:fine-tune T{k + 1}")
        for sp in out:
            m = data.tier(sp) == k
            out[sp][m] = pk[sp][m]
    return out


def m_stageA(data, seed, **_):
    st = data.student.to(DEVICE).eval()
    out = {}
    for sp in ("val", "test"):
        d = data.ds[sp]
        P = []
        with torch.no_grad():
            for i in range(0, len(d.target), 4096):
                e, f, m = (torch.tensor(a[i:i + 4096]).to(DEVICE) for a in (d.elem, d.frac, d.mask))
                _, p1, p2, p3 = st(e, f, m)
                t = torch.tensor(d.tier[i:i + 4096]).to(DEVICE)
                P.append(torch.stack([p1, p2, p3], 1).gather(1, t.unsqueeze(1)).squeeze(1).float().cpu())
        out[sp] = torch.cat(P).numpy() * data.std + data.mean
    return out


MODELS = {"dummy_tiermean": m_dummy, "magpie_gbm_fid": m_gbm_fid, "magpie_gbm_single": m_gbm_single,
          "magpie_rf_fid": m_rf_fid, "elemnet_mf": m_elemnet, "roost_mf": m_roost, "transfer_elemnet": m_transfer,
          "delta_gbm": m_delta, "ar1_gp": m_ar1_gp, "crabnet_stageA": m_stageA, "modnet_fid": m_modnet}
NEEDS_MAGPIE = {"magpie_gbm_fid", "magpie_gbm_single", "magpie_rf_fid", "delta_gbm", "ar1_gp"}
DETERMINISTIC = {"dummy_tiermean", "crabnet_stageA"}


def summary(out_root, extra_runs, align_root):
    rows = []
    for d in sorted(os.listdir(out_root)):
        p = os.path.join(out_root, d, "results.json")
        if os.path.exists(p):
            j = json.load(open(p))
            rows.append({"model": j["model"], "seed": j["seed"], **{f"test_{k}": v for k, v in j["test"].items()},
                         "val_macro": j["val"]["macro"]})
    for r in extra_runs:
        p = os.path.join(align_root, r, "results.json")
        if os.path.exists(p):
            j = json.load(open(p))
            t = j["test"]
            rows.append({"model": "distill:" + r.rsplit("_s", 1)[0], "seed": j["run"]["seed"],
                         "test_all": t["all"]["mae"], **{f"test_{k}": t["per_tier"][k]["mae"] for k in t["per_tier"]},
                         "test_with_structure": t["overlap"]["mae"], "test_without_structure": t["non_overlap"]["mae"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_root, "all_results.csv"), index=False)
    cols = ["test_all", "test_TIER_1", "test_TIER_2", "test_TIER_3", "test_with_structure", "test_without_structure"]
    g = df.groupby("model")[cols].agg(["mean", "std", "count"])
    lines = ["# Baselines on our splits (test MAE, eV; mean ± sd over seeds)", "",
             "| model | n seeds | all | Tier 1 | Tier 2 | Tier 3 | with structure | without structure |",
             "|---|---|---|---|---|---|---|---|"]
    for m in g.sort_values(("test_TIER_3", "mean")).index:
        cells = []
        for c in cols:
            mu, sdv = g.loc[m, (c, "mean")], g.loc[m, (c, "std")]
            cells.append(f"{mu:.4f}" + (f" ± {sdv:.4f}" if np.isfinite(sdv) else ""))
        lines.append(f"| {m} | {int(g.loc[m, ('test_all', 'count')])} | " + " | ".join(cells) + " |")
    open(os.path.join(out_root, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--scripts_dir", default=None)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--compare_runs", nargs="*", default=[],
                    help="step-2 runs to include in SUMMARY.md (e.g. final_ctrl_s42 final_best_s42 ...)")
    ap.add_argument("--force", action="store_true", help="recompute finished baselines")
    args = ap.parse_args()
    models = [m for m in ALL_MODELS if m != "modnet_fid"] if args.models == ["all"] else args.models
    bad = [m for m in models if m not in MODELS]
    if bad:
        sys.exit(f"unknown models {bad}; choose from {ALL_MODELS}")

    s2 = load_step2(find_scripts_dir(args.scripts_dir))
    out_root = os.path.join(s2.BASE_DIR, "models", "baselines")
    os.makedirs(out_root, exist_ok=True)
    data = Data(s2)
    F_mag = magpie_features(data, out_root, args.workers) if NEEDS_MAGPIE & set(models) else None
    for name in models:
        for seed in (args.seeds[:1] if name in DETERMINISTIC else args.seeds):
            d = os.path.join(out_root, f"{name}_s{seed}", "results.json")
            if os.path.exists(d) and not args.force:
                print(f"[{name} s{seed}] done already (use --force to redo)")
                continue
            print(f"\n=== {name}  seed {seed}  ({time.strftime('%H:%M:%S')}) ===")
            t0 = time.time()
            pred = MODELS[name](data, seed, F_mag=F_mag, args=args)
            if pred is None:
                continue
            save(name, seed, data, pred, out_root, {"runtime_s": time.time() - t0})
    summary(out_root, args.compare_runs, s2.ALIGN_ROOT)
    print(f"\nSaved to {out_root}  (pair with any run:  python3 compare_runs.py <baseline dir> <run dir>)")


if __name__ == "__main__":
    main()
