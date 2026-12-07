#!/usr/bin/env python3
"""
READ-ONLY check of the Matbench expt_gap predictions before submission.
Writes nothing. Run from ~/material_discovery_gnn:
    python3 matbench_check.py

1. Fold check: are the test rows in every fold/seed exactly Matbench's
   official test set for that fold (ids from the matbench package itself)?
2. Seed order check: do all seeds list the same rows in the same order?
3. Scores: single-model and seed-ensemble MAE, all rows and the
   leak_free subset (compositions not seen in our DFT training data).
"""
import glob, sys
import numpy as np, pandas as pd
from matbench.metadata import mbv01_validation as V

R = "models/rubtsov"
MODELS = ("crabnet_final_best", "crabnet_final_ctrl", "imkt_modernbert")
official = V.splits.matbench_expt_gap
problems = 0

def mbid(r):
    return f"mb-expt-gap-{int(r) + 1:04d}"

print("=" * 70, "\n1-2. FOLD + SEED ORDER CHECK\n" + "=" * 70)
for fold in range(5):
    off = set(official[f"fold_{fold}"].test)
    for name in MODELS:
        files = sorted(glob.glob(f"{R}/matbench_expt_gap_f{fold}/{name}_s*/test_predictions.csv"))
        if not files:
            print(f"  fold {fold} {name}: NO FILES"); problems += 1; continue
        ref = None
        for p in files:
            d = pd.read_csv(p)
            ids = [mbid(r) for r in d["row_id"]]
            seed = p.split("/")[-2].split("_s")[-1]
            ok_set = set(ids) == off and len(ids) == len(off)
            ok_order = ref is None or ids == ref
            if ref is None: ref = ids
            if not (ok_set and ok_order):
                problems += 1
                print(f"  fold {fold} {name} s{seed}: set_match={ok_set} "
                      f"same_order_as_first_seed={ok_order} "
                      f"(missing {len(off - set(ids))}, extra {len(set(ids) - off)})")
        print(f"  fold {fold} {name}: {len(files)} seeds, {len(ref)} rows "
              f"(official {len(off)}) checked")
print("  RESULT:", "ALL MATCH OFFICIAL SPLITS" if problems == 0 else f"{problems} PROBLEM(S) - see above")

print("\n" + "=" * 70, "\n3. SCORES (mean over 5 folds)\n" + "=" * 70)
for name in MODELS:
    rows = {"all": ([], []), "leak_free": ([], [])}
    nlf, ntot = 0, 0
    for fold in range(5):
        files = sorted(glob.glob(f"{R}/matbench_expt_gap_f{fold}/{name}_s*/test_predictions.csv"))
        if not files: continue
        D = [pd.read_csv(p).set_index("row_id") for p in files]
        idx = D[0].index
        y = D[0]["target"].values
        P = np.stack([d.loc[idx, "pred"].values for d in D])   # align by row_id
        lf = D[0]["leak_free"].astype(bool).values
        nlf += lf.sum(); ntot += len(lf)
        for key, m in (("all", np.ones_like(lf)), ("leak_free", lf)):
            rows[key][0].append(np.mean([np.abs(q[m] - y[m]).mean() for q in P]))
            rows[key][1].append(np.abs(P[:, m].mean(0) - y[m]).mean())
    print(f"  {name}")
    for key, (s, e) in rows.items():
        print(f"     {key:9s}: single {np.mean(s):.4f} | ensemble {np.mean(e):.4f} "
              f"(fold sd {np.std(e):.4f})")
    print(f"     leak_free rows: {nlf}/{ntot} ({100 * nlf / ntot:.1f}%)")

d0 = pd.read_csv(sorted(glob.glob(f"{R}/matbench_expt_gap_f0/crabnet_final_best_s*/test_predictions.csv"))[0])
print("\n  Overlap flags in fold 0 (crabnet_final_best):")
for c in ("in_our_train", "in_our_train_t3", "in_our_val", "leak_free"):
    print(f"     {c:16s} True in {int(d0[c].astype(bool).sum())}/{len(d0)} rows")
sys.exit(0)
