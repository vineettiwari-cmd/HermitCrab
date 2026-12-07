#!/usr/bin/env python3
"""
EXPERIMENT A -- Does contrastive distillation put STRUCTURAL information into
the composition-only student's embedding?

Why this is needed
------------------
Composition -> structure retrieval (77 % top-1 for the `full` run) can be won
by recognising the COMPOSITION alone, because the ALIGNN embedding carries a
strong fingerprint of which elements are present.  The `full` run itself
already reached ~58 % top-1 with the student encoder FROZEN (Phase A).  So
retrieval by itself does not prove structure transfer.

What this script measures
-------------------------
1. STRUCTURE PROBES on frozen embeddings.  For every test composition that has
   a teacher structure (the same lowest-energy polymorph step 1 used) it
   computes structure-only labels with pymatgen:
       crystal system (7 classes), space group (top-15 + "other"),
       formula units per primitive cell (Z), volume per atom, mean
       coordination number.
   Plus two COMPOSITION-ONLY CONTROLS that any composition model should already
   know (number of elements, mean electronegativity).
   Probes are fitted on TRAIN compositions and scored on TEST compositions:
       linear probe  (logistic / ridge on standardised features)  -- primary
       kNN probe     (k=15, cosine)                               -- neighbourhoods
   Representations compared (all evaluated on identical compositions):
       composition_fractions  raw element-fraction vector (no learning)
       stageA                 student before distillation
       <each run>             students after alignment (e.g. label_s42 = fine-tune
                              control without teacher, full_t1pred_s42 = contrastive)
       teacher_z              ALIGNN embedding (sees the structure; reference ceiling)
   Paired bootstrap 95 % CIs for (run - stageA) on every label.

2. FAIR RETRIEVAL CONTROL.  For every representation, identical FRESH
   contrastive heads are trained on train compositions and composition ->
   structure retrieval is evaluated on test compositions.  If the raw element
   fractions retrieve nearly as well as the distilled student, retrieval is
   measuring composition identity, not structure.

Reading the verdict
-------------------
Structure transfer is supported only if the distilled run beats stageA on the
structural labels (CI above 0), beats the `label` fine-tune control by more,
and the composition controls stay unchanged.

Usage (from ~/material_discovery_gnn/scripts, which must contain
step2_align_crabnet_to_alignn.py):
    python3 ../experiments/experiment_A_structure_probes/probe_structure.py \
        --runs label_s42 full_t1pred_s42
Results: <BASE_DIR>/results/structure_probes/
"""
import os
import sys
import json
import math
import time
import copy
import argparse
import importlib.util
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch

try:                                   # pandas' to_markdown needs 'tabulate'; fall back to plain text
    import tabulate  # noqa: F401
except ImportError:
    pd.DataFrame.to_markdown = lambda self, **kw: "```\n" + self.to_string(**kw) + "\n```"
import torch.nn as nn
import torch.nn.functional as F

STRUCT_COLS = ["elements", "positions", "cell", "pbc"]
CLASS_LABELS = ["crystal_system", "spacegroup"]
REG_LABELS = ["log2_Z", "log_volume_per_atom", "mean_coordination"]
CONTROL_LABELS = ["n_elements", "mean_electronegativity"]
CRYSTAL_SYSTEMS = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]


# =============================================================================
# helpers
# =============================================================================
def find_scripts_dir(cli_value):
    cands = [cli_value] if cli_value else []
    here = os.path.dirname(os.path.abspath(__file__))
    cands += [os.getcwd(), here, os.path.join(here, ".."),
              os.path.expanduser("~/material_discovery_gnn/scripts")]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "step2_align_crabnet_to_alignn.py")):
            return os.path.abspath(c)
    sys.exit("Cannot find step2_align_crabnet_to_alignn.py. Run from your scripts folder "
             "or pass --scripts_dir.")


def load_step2(scripts_dir):
    spec = importlib.util.spec_from_file_location("s2", os.path.join(scripts_dir, "step2_align_crabnet_to_alignn.py"))
    s2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2)
    return s2


def parse_value(text):
    import ast
    if isinstance(text, (list, tuple)):
        return text
    t = str(text).strip()
    try:
        return json.loads(t)
    except Exception:
        return ast.literal_eval(t)


def structure_labels(args):
    """Runs in a worker process. Returns structure-only labels for one structure."""
    cid, elements, positions, cell = args
    import warnings
    import signal
    warnings.filterwarnings("ignore")            # pymatgen: "No Pauling electronegativity for He/Ne/Ar" etc.
    from pymatgen.core import Structure, Lattice, Element
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    out = {"composition_group_id": cid, "ok": False}

    def _timeout(*_):
        raise TimeoutError("structure took > 60 s")
    signal.signal(signal.SIGALRM, _timeout)
    signal.alarm(60)                             # never let one pathological cell stall the pool
    try:
        els = list(parse_value(elements))
        pos = np.asarray(parse_value(positions), dtype=float)
        lat = np.asarray(parse_value(cell), dtype=float)
        s = Structure(Lattice(lat), els, pos, coords_are_cartesian=True)
        if len(s) > 500:
            raise ValueError(f"{len(s)} sites (> 500), skipped")
        sga = SpacegroupAnalyzer(s, symprec=0.1, angle_tolerance=5)
        out["crystal_system"] = sga.get_crystal_system()
        out["spacegroup"] = int(sga.get_space_group_number())
        prim = sga.find_primitive() or s
        out["log2_Z"] = float(np.log2(max(1, prim.composition.get_reduced_formula_and_factor()[1])))
        out["volume_per_atom"] = float(s.volume / len(s))
        radii = {}
        for sp in s.composition.elements:
            r = Element(str(sp)).atomic_radius
            radii[str(sp)] = float(r) if r is not None else 1.4
        sites = list(range(len(s))) if len(s) <= 120 else list(range(0, len(s), max(1, len(s) // 120)))
        cns = []
        for i in sites:
            site = s[i]
            nb = s.get_neighbors(site, 4.5)
            ri = radii[str(site.specie)]
            cns.append(sum(1 for n in nb if n.nn_distance < 1.25 * (ri + radii[str(n.specie)])))
        out["mean_coordination"] = float(np.mean(cns))
        out["ok"] = True
    except Exception as exc:  # noqa: BLE001 -- record and skip unparsable structures
        out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        signal.alarm(0)
    return out


def select_structures(csv_path, comps_needed, energy_col, chunk=50000):
    """Same rule as step 1: lowest `energy_col` per composition, else first record."""
    comps_needed = set(comps_needed)
    head = pd.read_csv(csv_path, nrows=0).columns
    use_e = energy_col if (energy_col and energy_col in head) else None
    cols = ["composition_group_id"] + ([use_e] if use_e else [])
    best = {}                                  # comp -> (energy, global_row)
    offset = 0
    for ch in pd.read_csv(csv_path, usecols=cols, chunksize=chunk, low_memory=False):
        ch = ch.reset_index(drop=True)
        en = pd.to_numeric(ch[use_e], errors="coerce").to_numpy() if use_e else np.full(len(ch), np.nan)
        for j, (c, e) in enumerate(zip(ch["composition_group_id"].astype(str), en)):
            if c not in comps_needed:
                continue
            key = (0 if not np.isnan(e) else 1, e if not np.isnan(e) else 0.0)
            if c not in best or key < best[c][0]:
                best[c] = (key, offset + j)
        offset += len(ch)
    want = {row: c for c, (_, row) in best.items()}
    rows = []
    offset = 0
    for ch in pd.read_csv(csv_path, usecols=["composition_group_id"] + STRUCT_COLS, chunksize=chunk,
                          low_memory=False):
        ch = ch.reset_index(drop=True)
        idx = [j for j in range(len(ch)) if (offset + j) in want]
        if idx:
            rows.append(ch.iloc[idx])
        offset += len(ch)
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["composition_group_id"] + STRUCT_COLS)
    df["composition_group_id"] = df["composition_group_id"].astype(str)
    return df.drop_duplicates("composition_group_id"), use_e


TEACHER_CSV_DIR = None      # set from --teacher_csv_dir


def find_teacher_csv(split, s2):
    """teacher_<split>.csv: --teacher_csv_dir first, then data/splits/teacher/, then data/splits/."""
    name = f"teacher_{split}.csv"
    cands = ([os.path.join(TEACHER_CSV_DIR, name)] if TEACHER_CSV_DIR else []) + [
        os.path.join(s2.SPLITS_DIR, "teacher", name),
        os.path.join(s2.SPLITS_DIR, name)]
    for c in cands:
        if os.path.exists(c):
            return c
    for root, _, files in os.walk(s2.SPLITS_DIR):          # last resort: search under data/splits
        if name in files:
            return os.path.join(root, name)
    sys.exit(f"Cannot find {name}. Looked in: {cands} and below {s2.SPLITS_DIR}. "
             f"Pass --teacher_csv_dir /path/to/folder")


def rows_by_global_index(csv_path, comp_to_row, chunk=50000):
    """Read exactly the CSV rows step 1 embedded (pack['selected_global_index'])."""
    want = {int(r): c for c, r in comp_to_row.items()}
    parts, offset = [], 0
    for ch in pd.read_csv(csv_path, usecols=["composition_group_id"] + STRUCT_COLS, chunksize=chunk,
                          low_memory=False):
        ch = ch.reset_index(drop=True)
        idx = [j for j in range(len(ch)) if (offset + j) in want]
        if idx:
            sub = ch.iloc[idx].copy()
            sub["_expected"] = [want[offset + j] for j in idx]
            parts.append(sub)
        offset += len(ch)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["composition_group_id", "_expected"] + STRUCT_COLS)
    df["composition_group_id"] = df["composition_group_id"].astype(str)
    match = float((df["composition_group_id"] == df["_expected"].astype(str)).mean()) if len(df) else 0.0
    return df, match


def compute_labels(split, comps, s2, pack, out_dir, workers):
    cache = os.path.join(out_dir, f"structure_labels_{split}.csv")
    have = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=["composition_group_id"])
    have["composition_group_id"] = have["composition_group_id"].astype(str)
    todo = sorted(set(comps) - set(have["composition_group_id"]))
    if todo:
        csv_path = find_teacher_csv(split, s2)
        print(f"[{split}] selecting structures for {len(todo):,} compositions from {csv_path}")
        t0 = time.time()
        energy_col = pack.get("energy_column_used")
        df = None
        if "selected_global_index" in pack:
            ids = [str(c) for c in pack["composition_ids"]]
            gidx = np.asarray(pack["selected_global_index"]).astype(np.int64)
            c2r = {c: r for c, r in zip(ids, gidx) if c in set(todo)}
            df, match = rows_by_global_index(csv_path, c2r)
            if match > 0.99:
                print(f"[{split}] structures: EXACTLY the rows step 1 embedded (selected_global_index; "
                      f"composition ids match {100 * match:.1f}%)")
            else:
                print(f"[{split}] selected_global_index does not line up with this CSV "
                      f"(id match {100 * match:.1f}%); falling back to the polymorph rule")
                df = None
        if df is None:
            df, used = select_structures(csv_path, todo, energy_col)
            print(f"[{split}] polymorph rule: lowest '{used}'" if used else
                  f"[{split}] polymorph rule: first record per composition (step 1 recorded energy column: "
                  f"{energy_col!r}). Labels may come from a different polymorph than the teacher embedding "
                  f"for some compositions; the teacher_z column shows how much that matters.")
        jobs = list(zip(df["composition_group_id"], df["elements"], df["positions"], df["cell"]))
        print(f"[{split}] computing symmetry/geometry labels for {len(jobs):,} structures "
              f"with {workers} workers ...")
        res = []
        with mp.get_context("fork").Pool(workers) as pool:
            for k, r in enumerate(pool.imap_unordered(structure_labels, jobs, chunksize=64), 1):
                res.append(r)
                if k % 1000 == 0 or k == len(jobs):
                    print(f"   {k:,}/{len(jobs):,}  ({time.time() - t0:.0f}s)")
        new = pd.DataFrame(res)
        if "error" in new:
            errs = new.loc[~new["ok"], "error"].astype(str).str.split(":").str[0].value_counts()
            if len(errs):
                print(f"[{split}] skipped structures by reason: {errs.to_dict()}")
        have = pd.concat([have, new], ignore_index=True)
        have.to_csv(cache, index=False)
    lab = have[have["composition_group_id"].isin(set(comps))].copy()
    lab = lab[lab["ok"].astype(str).str.lower() == "true"] if lab["ok"].dtype == object else lab[lab["ok"]]
    print(f"[{split}] usable structure labels: {len(lab):,}/{len(comps):,}")
    return lab.set_index("composition_group_id")


def composition_controls(formulas):
    from pymatgen.core import Composition
    n_el, en = [], []
    for f in formulas:
        c = Composition(f)
        n_el.append(len(c.elements))
        try:
            en.append(float(c.average_electroneg))
        except Exception:
            en.append(np.nan)
    return np.array(n_el, float), np.array(en, float)


@torch.no_grad()
def embed(encoder, formulas, s2, device, bs=2048):
    encoder.eval()
    parsed = [s2.parse_formula(f) for f in formulas]
    out = []
    for i in range(0, len(parsed), bs):
        p = parsed[i:i + bs]
        e, fr, m = [torch.from_numpy(np.stack([q[j] for q in p])).to(device) for j in range(3)]
        out.append(encoder(e, fr, m).float().cpu())
    return torch.cat(out).numpy()


def fraction_vectors(formulas, s2):
    v = np.zeros((len(formulas), s2.VOCAB_SIZE), np.float32)
    for i, f in enumerate(formulas):
        idx, fr, mk = s2.parse_formula(f)
        v[i, idx[mk]] = fr[mk]
    return v


# =============================================================================
# probes
# =============================================================================
def run_probes(Xtr, Xte, ytr, yte, kind, seed):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    An = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-12)
    Bn = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-12)
    res = {}
    if kind == "class":
        lin = LogisticRegression(max_iter=3000, C=1.0, random_state=seed).fit(A, ytr)
        knn = KNeighborsClassifier(n_neighbors=15, metric="cosine", weights="distance").fit(An, ytr)
        for name, model, Z in (("linear", lin, B), ("knn", knn, Bn)):
            pred = model.predict(Z)
            res[name] = {"per_sample": (pred == yte).astype(float), "pred": pred}
    else:
        lin = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(A, ytr)
        knn = KNeighborsRegressor(n_neighbors=15, metric="cosine", weights="distance").fit(An, ytr)
        for name, model, Z in (("linear", lin, B), ("knn", knn, Bn)):
            pred = model.predict(Z)
            res[name] = {"per_sample": (pred - yte) ** 2, "pred": pred}
    return res


def score(per_sample, y, kind):
    if kind == "class":
        return float(per_sample.mean())                       # accuracy
    sst = float(np.sum((y - y.mean()) ** 2))
    return float(1 - per_sample.sum() / sst) if sst > 0 else float("nan")   # R^2


def macro_f1(y, pred):
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, average="macro", zero_division=0))


def paired_bootstrap(a, b, y, kind, n=1000, seed=0):
    """CI of score(b) - score(a) over resampled test compositions."""
    rng = np.random.default_rng(seed)
    N = len(a)
    idx = rng.integers(0, N, size=(n, N))
    if kind == "class":
        d = b[idx].mean(1) - a[idx].mean(1)
    else:
        yy = y[idx]
        sst = ((yy - yy.mean(1, keepdims=True)) ** 2).sum(1)
        d = (a[idx].sum(1) - b[idx].sum(1)) / sst            # R2_b - R2_a
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# =============================================================================
# retrieval control (fresh heads for every representation)
# =============================================================================
def head(i, o=128):
    return nn.Sequential(nn.Linear(i, 256), nn.GELU(), nn.Linear(256, o))


def retrieval_control(Xtr, Ztr, Xte, Zte, epochs, device, seed, bs=512):
    torch.manual_seed(seed)
    mx, sx = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    mz, sz = Ztr.mean(0, keepdims=True), Ztr.std(0, keepdims=True) + 1e-6
    Xtr_, Xte_ = torch.tensor((Xtr - mx) / sx).float().to(device), torch.tensor((Xte - mx) / sx).float().to(device)
    Ztr_, Zte_ = torch.tensor((Ztr - mz) / sz).float().to(device), torch.tensor((Zte - mz) / sz).float().to(device)
    gs, gt = head(Xtr.shape[1]).to(device), head(Ztr.shape[1]).to(device)
    ls = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=device))
    opt = torch.optim.AdamW(list(gs.parameters()) + list(gt.parameters()) + [ls], lr=1e-3, weight_decay=1e-5)
    n = len(Xtr_)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n - 1, bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            s = F.normalize(gs(Xtr_[b]), dim=-1)
            t = F.normalize(gt(Ztr_[b]), dim=-1)
            logits = ls.exp().clamp(max=100) * s @ t.T
            lab = torch.arange(len(b), device=device)
            loss = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                ls.clamp_(0, math.log(100))
    gs.eval(); gt.eval()
    with torch.no_grad():
        S = F.normalize(gs(Xte_), dim=-1)
        T = F.normalize(gt(Zte_), dim=-1)
        ranks = []
        for i in range(0, len(S), 2048):
            sim = S[i:i + 2048] @ T.T
            diag = sim[torch.arange(len(sim)), torch.arange(i, i + len(sim))].unsqueeze(1)
            ranks.append((sim > diag).sum(1) + 1)
        r = torch.cat(ranks).float().cpu().numpy()
    return {"n": int(len(r)), "top1": float((r <= 1).mean()), "top5": float((r <= 5).mean()),
            "top10": float((r <= 10).mean()), "mrr": float((1 / r).mean()), "median_rank": float(np.median(r)),
            "chance_top1": 1.0 / len(r)}


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None,
                    help="alignment run folders under models/alignment (default: all with best.pt)")
    ap.add_argument("--scripts_dir", default=None)
    ap.add_argument("--teacher_csv_dir", default=None,
                    help="folder with teacher_{train,test}.csv (default: data/splits/teacher, then data/splits)")
    ap.add_argument("--eval_split", choices=["test", "val"], default="test",
                    help="val = score probes and retrieval on validation compositions (go/no-go decisions); "
                         "keep test for the final table")
    ap.add_argument("--max_train", type=int, default=20000,
                    help="train compositions used for the structure probes (labels are costly)")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--retrieval_epochs", type=int, default=20)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    global TEACHER_CSV_DIR
    TEACHER_CSV_DIR = args.teacher_csv_dir

    t_start = time.time()
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)   # pymatgen electronegativity noise
    s2 = load_step2(find_scripts_dir(args.scripts_dir))
    device = s2.DEVICE
    EV = args.eval_split
    out_dir = os.path.join(s2.BASE_DIR, "results", "structure_probes" + getattr(s2, "TEACHER_TAG", "")
                           + ("_valgate" if EV == "val" else ""))
    print(f"scoring split: {EV} (probes and retrieval heads are fitted on train compositions)")
    print(f"teacher packs: {s2.TEACHER_EMB_DIR}")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---------------- students ----------------
    print("=" * 90 + "\nLOADING STUDENTS\n" + "=" * 90)
    base_student, _ = s2.build_student_from_checkpoint(allow_extra_keys=True)
    students = {"stageA": base_student.to(device)}
    run_names = args.runs
    if not run_names:
        run_names = sorted(d for d in os.listdir(s2.ALIGN_ROOT)
                           if os.path.exists(os.path.join(s2.ALIGN_ROOT, d, "best.pt")))
    own_retrieval = {}
    for r in run_names:
        p = os.path.join(s2.ALIGN_ROOT, r, "best.pt")
        if not os.path.exists(p):
            sys.exit(f"run '{r}' has no best.pt at {p}")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        st = copy.deepcopy(base_student)
        st.load_state_dict(ck["student_state_dict"])
        students[r] = st.to(device)
        rj = os.path.join(s2.ALIGN_ROOT, r, "results.json")
        if os.path.exists(rj):
            own_retrieval[r] = json.load(open(rj)).get("test_retrieval") or {}
        print(f"  loaded {r} (best epoch {ck.get('epoch')})")

    # ---------------- compositions ----------------
    packs = {sp: torch.load(os.path.join(s2.TEACHER_EMB_DIR, f"teacher_embeddings_{sp}.pt"),
                            map_location="cpu", weights_only=False) for sp in ("train", EV)}
    energy_col = packs["train"].get("energy_column_used")
    formulas = {}
    for sp in ("train", EV):
        d = pd.read_csv(s2.MASTER_FILES[sp], usecols=[s2.COMPOSITION_COLUMN, s2.FORMULA_COLUMN], low_memory=False)
        d = d.dropna().astype(str).drop_duplicates(s2.COMPOSITION_COLUMN)
        formulas[sp] = dict(zip(d[s2.COMPOSITION_COLUMN], d[s2.FORMULA_COLUMN]))
    zt, comps = {}, {}
    for sp in ("train", EV):
        ids = [str(c) for c in packs[sp]["composition_ids"]]
        keep = [i for i, c in enumerate(ids) if c in formulas[sp]]
        ok = []
        for i in keep:                                    # same parsing rule as the student
            try:
                s2.parse_formula(formulas[sp][ids[i]]); ok.append(i)
            except Exception:
                pass
        comps[sp] = [ids[i] for i in ok]
        zt[sp] = packs[sp]["z_struct"][ok].numpy()
        print(f"[{sp}] compositions with teacher embedding and student formula: {len(ok):,}")

    # ---------------- representations ----------------
    print("=" * 90 + "\nEMBEDDING COMPOSITIONS\n" + "=" * 90)
    reps = {}
    f_tr = [formulas["train"][c] for c in comps["train"]]
    f_te = [formulas[EV][c] for c in comps[EV]]
    reps["composition_fractions"] = (fraction_vectors(f_tr, s2), fraction_vectors(f_te, s2))
    for name, st in students.items():
        reps[name] = (embed(st.encoder, f_tr, s2, device), embed(st.encoder, f_te, s2, device))
    reps["teacher_z"] = (zt["train"], zt[EV])

    # ---------------- retrieval control ----------------
    print("=" * 90 + "\nRETRIEVAL CONTROL (fresh, identical heads for every representation)\n" + "=" * 90)
    retrieval = {}
    for name, (Xtr, Xte) in reps.items():
        if name == "teacher_z":
            continue
        retrieval[name] = retrieval_control(Xtr, zt["train"], Xte, zt[EV], args.retrieval_epochs,
                                            device, args.seed)
        r = retrieval[name]
        print(f"  {name:28s} top1={r['top1']:.4f}  top5={r['top5']:.4f}  median rank={r['median_rank']:.0f}"
              f"/{r['n']}  (chance top1 {r['chance_top1']:.6f})")

    # ---------------- structure labels ----------------
    print("=" * 90 + "\nSTRUCTURE LABELS (same polymorph rule as step 1)\n" + "=" * 90)
    tr_idx = np.arange(len(comps["train"]))
    if len(tr_idx) > args.max_train:
        tr_idx = np.sort(rng.choice(tr_idx, args.max_train, replace=False))
    lab_tr = compute_labels("train", [comps["train"][i] for i in tr_idx], s2, packs["train"], out_dir, args.workers)
    lab_te = compute_labels(EV, comps[EV], s2, packs[EV], out_dir, args.workers)
    tr_keep = np.array([i for i in tr_idx if comps["train"][i] in lab_tr.index])
    te_keep = np.array([i for i, c in enumerate(comps[EV]) if c in lab_te.index])
    Ltr = lab_tr.loc[[comps["train"][i] for i in tr_keep]]
    Lte = lab_te.loc[[comps[EV][i] for i in te_keep]]
    ne_tr, en_tr = composition_controls([f_tr[i] for i in tr_keep])
    ne_te, en_te = composition_controls([f_te[i] for i in te_keep])
    top = Ltr["spacegroup"].astype(int).value_counts().index[:15].tolist()
    y = {
        "crystal_system": (Ltr["crystal_system"].astype(str).values, Lte["crystal_system"].astype(str).values, "class"),
        "spacegroup": (np.where(Ltr["spacegroup"].astype(int).isin(top), Ltr["spacegroup"].astype(int), -1),
                       np.where(Lte["spacegroup"].astype(int).isin(top), Lte["spacegroup"].astype(int), -1), "class"),
        "log2_Z": (Ltr["log2_Z"].astype(float).values, Lte["log2_Z"].astype(float).values, "reg"),
        # log of the clipped volume: raw volume/atom R2 was ~0.03 everywhere, dominated by outlier cells
        "log_volume_per_atom": (np.log(np.clip(Ltr["volume_per_atom"].astype(float).values, 2.0, 200.0)),
                                np.log(np.clip(Lte["volume_per_atom"].astype(float).values, 2.0, 200.0)), "reg"),
        "mean_coordination": (Ltr["mean_coordination"].astype(float).values,
                              Lte["mean_coordination"].astype(float).values, "reg"),
        "n_elements": (ne_tr, ne_te, "reg"),
        "mean_electronegativity": (en_tr, en_te, "reg"),
    }
    print(f"probe set: {len(tr_keep):,} train / {len(te_keep):,} {EV} compositions | "
          f"crystal systems in {EV}: {pd.Series(y['crystal_system'][1]).value_counts().to_dict()}")

    # ---------------- probes ----------------
    print("=" * 90 + f"\nPROBES (fit on train compositions, scored on {EV} compositions)\n" + "=" * 90)
    rows, per_sample = [], {}
    for lname, (ytr, yte, kind) in y.items():
        ok_tr = ~pd.isna(ytr) if kind == "reg" else np.ones(len(ytr), bool)
        ok_te = ~pd.isna(yte) if kind == "reg" else np.ones(len(yte), bool)
        for rname, (Xtr, Xte) in reps.items():
            res = run_probes(Xtr[tr_keep][ok_tr], Xte[te_keep][ok_te], ytr[ok_tr], yte[ok_te], kind, args.seed)
            for probe, r in res.items():
                val = score(r["per_sample"], yte[ok_te].astype(float) if kind == "reg" else yte[ok_te], kind)
                extra = macro_f1(yte[ok_te], r["pred"]) if kind == "class" else \
                    float(np.mean(np.sqrt(r["per_sample"])))
                rows.append({"label": lname, "type": "control" if lname in CONTROL_LABELS else "structure",
                             "metric": "accuracy" if kind == "class" else "R2", "probe": probe,
                             "representation": rname, "score": val,
                             "secondary": extra, "secondary_metric": "macro_F1" if kind == "class" else "MAE",
                             "n_test": int(ok_te.sum())})
                per_sample[(lname, probe, rname)] = (r["per_sample"], yte[ok_te], kind)
    probes = pd.DataFrame(rows)
    probes.to_csv(os.path.join(out_dir, "probe_scores.csv"), index=False)

    # ---------------- paired comparisons vs stageA ----------------
    comp_rows = []
    for (lname, probe, rname), (ps, yy, kind) in per_sample.items():
        if rname in ("stageA",):
            continue
        a = per_sample[(lname, probe, "stageA")][0]
        yv = yy.astype(float) if kind == "reg" else yy
        lo, hi = paired_bootstrap(a, ps, yv, kind, n=args.bootstrap, seed=args.seed)
        comp_rows.append({"label": lname, "probe": probe, "representation": rname,
                          "delta_vs_stageA": score(ps, yv, kind) - score(a, yv, kind), "ci_low": lo, "ci_high": hi,
                          "significant": (lo > 0) or (hi < 0)})
    comps_df = pd.DataFrame(comp_rows)
    comps_df.to_csv(os.path.join(out_dir, "deltas_vs_stageA.csv"), index=False)

    # ---------------- report ----------------
    order = ["composition_fractions", "stageA"] + run_names + ["teacher_z"]
    lines = ["# Experiment A: structure probes and retrieval control", ""]
    lines.append(f"## Linear probe scores on {EV} compositions (accuracy for classes, R² otherwise)\n")
    pt = probes[probes.probe == "linear"].pivot_table(index="label", columns="representation", values="score")
    pt = pt.reindex(list(y.keys()))[[c for c in order if c in pt.columns]]
    lines.append(pt.round(4).to_markdown())
    lines.append("\n## kNN probe scores\n")
    pk = probes[probes.probe == "knn"].pivot_table(index="label", columns="representation", values="score")
    pk = pk.reindex(list(y.keys()))[[c for c in order if c in pk.columns]]
    lines.append(pk.round(4).to_markdown())
    lines.append("\n## Change vs stageA (linear probe) with 95 % paired-bootstrap CI\n")
    dl = comps_df[(comps_df.probe == "linear") & comps_df.representation.isin(run_names)].copy()
    dl["delta (CI)"] = dl.apply(lambda r: f"{r.delta_vs_stageA:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]"
                                + (" *" if r.significant else ""), axis=1)
    lines.append(dl.pivot(index="label", columns="representation", values="delta (CI)")
                 .reindex(list(y.keys())).to_markdown())
    lines.append(f"\n## Retrieval with fresh identical heads ({EV} compositions)\n")
    rt = pd.DataFrame(retrieval).T[["top1", "top5", "top10", "median_rank", "n"]]
    rt = rt.reindex([c for c in order if c in rt.index])
    lines.append(rt.round(4).to_markdown())
    if own_retrieval:
        lines.append("\nRetrieval reported by the runs themselves (their own trained heads): " +
                     "; ".join(f"{k}: top1={v.get('top1', float('nan')):.4f}" for k, v in own_retrieval.items()
                               if v))

    # ---------------- verdict ----------------
    lines.append("\n## Verdict\n")
    struct_labels = CLASS_LABELS + REG_LABELS
    ctrl = [r for r in run_names if r.startswith("label")]
    for r in run_names:
        if r in ctrl:
            continue
        d = dl[dl.representation == r].set_index("label")
        sig_up = [l for l in struct_labels if l in d.index and d.loc[l, "ci_low"] > 0]
        beats_ctrl = []
        for l in sig_up:
            c_delta = max([dl[(dl.representation == c) & (dl.label == l)].delta_vs_stageA.max() for c in ctrl] or [0])
            if d.loc[l, "delta_vs_stageA"] > c_delta:
                beats_ctrl.append(l)
        ctrl_shift = max(abs(d.loc[l, "delta_vs_stageA"]) for l in CONTROL_LABELS if l in d.index)
        fp, sa, rr = retrieval["composition_fractions"]["top1"], retrieval["stageA"]["top1"], retrieval[r]["top1"]
        lines.append(f"**{r}**")
        lines.append(f"- structural labels significantly improved vs stageA: {sig_up or 'none'}")
        lines.append(f"- of those, improved more than the no-teacher fine-tune control {ctrl or '(none given)'}: "
                     f"{beats_ctrl or 'none'}")
        lines.append(f"- largest change on composition-only controls: {ctrl_shift:.4f} "
                     f"({'stable' if ctrl_shift < 0.02 else 'CHANGED -- interpret structural gains with care'})")
        lines.append(f"- retrieval top-1 with fresh heads: element fractions {fp:.3f}, stageA {sa:.3f}, {r} {rr:.3f}")
        if len(beats_ctrl) >= 2 and ctrl_shift < 0.02:
            v = ("SUPPORTED: the distilled embedding carries more structural information than the "
                 "pre-distillation student, beyond what fine-tuning alone gives.")
        elif sig_up:
            v = ("PARTIAL: some structural labels improve; check whether the fine-tune control explains them.")
        else:
            v = ("NOT SUPPORTED: no structural label improves; retrieval gains reflect composition "
                 "identification rather than structure transfer.")
        if fp >= 0.8 * rr:
            v += (f" Retrieval note: raw element fractions reach {fp:.3f} top-1 vs {rr:.3f} for {r} "
                  "with identical fresh heads, so retrieval mostly measures composition identity "
                  "and should not be reported as evidence of structure transfer on its own.")
        lines.append(f"- **{v}**\n")
    lines.append(f"\nRuntime {time.time() - t_start:.0f}s. Files: probe_scores.csv, deltas_vs_stageA.csv, "
                 f"retrieval_control.json, structure_labels_*.csv")
    json.dump({"retrieval_fresh_heads": retrieval, "retrieval_own_heads": own_retrieval,
               "runs": run_names, "n_probe_train": int(len(tr_keep)), "n_probe_test": int(len(te_keep))},
              open(os.path.join(out_dir, "retrieval_control.json"), "w"), indent=2)
    report = "\n".join(lines)
    open(os.path.join(out_dir, "SUMMARY.md"), "w").write(report)
    print("\n" + report)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
