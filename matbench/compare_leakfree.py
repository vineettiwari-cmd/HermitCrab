#!/usr/bin/env python3
"""
READ-ONLY. Scores every Matbench expt_gap leaderboard entry on
(a) all test rows and (b) only the leak-free rows (compositions not in our
DFT training/validation data), next to our models. Writes nothing.

Needs a clone of the matbench repository (it holds every entry's predictions):
    git clone --depth 1 https://github.com/materialsproject/matbench.git ~/matbench
Run from ~/material_discovery_gnn:
    python3 compare_leakfree.py --repo ~/matbench
"""
import argparse, glob, gzip, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="~/matbench")
ap.add_argument("--root", default="models/rubtsov")
a = ap.parse_args()
repo = os.path.expanduser(a.repo)

def mbid(r): return f"mb-expt-gap-{int(r) + 1:04d}"

# ground truth + leak-free flags per fold, from our own prediction files
truth, leakfree = {}, {}
for f in range(5):
    p = sorted(glob.glob(f"{a.root}/matbench_expt_gap_f{f}/crabnet_final_best_s*/test_predictions.csv"))[0]
    d = pd.read_csv(p)
    ids = [mbid(r) for r in d["row_id"]]
    truth[f] = pd.Series(d["target"].values, index=ids)
    leakfree[f] = set(np.array(ids)[d["leak_free"].astype(bool).values])

def score(pred_by_fold):
    al, lf = [], []
    for f in range(5):
        y = truth[f]; p = pred_by_fold[f].reindex(y.index)
        assert p.notna().all(), f"missing predictions in fold {f}"
        e = (p - y).abs()
        al.append(e.mean()); lf.append(e[list(leakfree[f])].mean())
    return np.mean(al), np.mean(lf)

rows = []
for fn in glob.glob(f"{repo}/benchmarks/*/results.json.gz"):
    t = json.load(gzip.open(fn)).get("tasks", {})
    if "matbench_expt_gap" not in t: continue
    r = t["matbench_expt_gap"]["results"]
    preds = {f: pd.Series(r[f"fold_{f}"]["data"]) for f in range(5)}
    rows.append((fn.split("/")[-2].replace("matbench_v0.1_", ""),) + score(preds))

for name in ("crabnet_final_best", "crabnet_final_ctrl", "imkt_modernbert"):
    for kind in ("ensemble", "single"):
        preds, singles = {}, []
        for f in range(5):
            P = [pd.read_csv(p) for p in sorted(glob.glob(
                f"{a.root}/matbench_expt_gap_f{f}/{name}_s*/test_predictions.csv"))]
            S = [pd.Series(d["pred"].values, index=[mbid(x) for x in d["row_id"]]) for d in P]
            preds[f] = pd.concat(S, axis=1).mean(1) if kind == "ensemble" else S
        if kind == "ensemble":
            rows.append((f"OURS {name} (3-seed ens.)",) + score(preds))
        else:  # mean over seeds of each seed's score
            sc = [score({f: preds[f][i] for f in range(5)}) for i in range(len(preds[0]))]
            rows.append((f"OURS {name} (single, seed mean)",) + tuple(np.mean(sc, 0)))

n_lf = sum(len(v) for v in leakfree.values())
print(f"leak-free rows: {n_lf}/{sum(len(v) for v in truth.values())}\n")
print(f"{'rank':>4} {'entry':45s} {'MAE all':>8} {'MAE leak-free':>14} {'rank lf':>8}")
lf_rank = {r[0]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: r[2]))}
for i, (n, al, lf) in enumerate(sorted(rows, key=lambda r: r[1]), 1):
    print(f"{i:>4} {n:45s} {al:8.4f} {lf:14.4f} {lf_rank[n]:>8}")
