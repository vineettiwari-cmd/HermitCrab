#!/usr/bin/env python3
"""Rank step-2 runs on VALIDATION only (test is never read) and report the best configuration.

Score for every run (lower is better), from the validation metrics saved at its best epoch:
    guarded = mean(Tier-1, Tier-2, Tier-3 val MAE) + guard_weight x max(0, non-overlap val MAE - its value
              before alignment)
i.e. every tier counts equally, and a run is penalised if compositions WITHOUT a structure got worse.

Usage (from ~/material_discovery_gnn/scripts):
    python3 summarize_tuning.py --prefix tune_lc_            # table of all runs whose name starts with it
    python3 summarize_tuning.py --prefix tune_lc_ --best_args   # prints only the step-2 options of the best run
"""
import os
import sys
import json
import argparse
import numpy as np

ROOT = os.path.expanduser("~/material_discovery_gnn/models/alignment")


def load(run_dir):
    p = os.path.join(run_dir, "results.json")
    if not os.path.exists(p):
        return None
    j = json.load(open(p))
    if "val_at_best" not in j:
        return None                                    # produced by step 2 older than v5
    return j


def score(j, guard_weight):
    v = j["val_at_best"]
    tiers = [v["per_tier"][f"TIER_{k}"]["mae"] for k in (1, 2, 3) if v["per_tier"][f"TIER_{k}"]["n"]]
    macro = float(np.mean(tiers))
    drift = v["non_overlap"]["mae"] - j["baseline_val"]["non_overlap"]["mae"]
    return macro + guard_weight * max(0.0, drift), macro, drift


def args_of(j):
    r = j["run"]
    lam = r["lambdas"]
    out = [f"--lam_latent {lam['latent']}", f"--lam_contrast {lam['contrast']}", f"--lam_pred {lam['pred']}"]
    if lam["pred"] > 0:
        out += [f"--pred_mode {r.get('pred_mode', 'auto')}", f"--pred_cap {r.get('pred_cap', 1.0)}"]
    if r.get("lam_anchor", 0):
        out += [f"--lam_anchor {r['lam_anchor']}"]
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, nargs="+", help="run-name prefix(es) to include")
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--guard_weight", type=float, default=2.0)
    ap.add_argument("--best_args", action="store_true", help="print only the best run's step-2 options")
    ap.add_argument("--best_name", action="store_true", help="print only the best run's name")
    a = ap.parse_args()
    rows = []
    for d in sorted(os.listdir(a.root)):
        if not any(d.startswith(p) for p in a.prefix):
            continue
        j = load(os.path.join(a.root, d))
        if j is None:
            continue
        sc, macro, drift = score(j, a.guard_weight)
        v = j["val_at_best"]
        rows.append((sc, d, macro, drift, v, j))
    if not rows:
        sys.exit(f"no finished v5 runs with prefix {a.prefix} in {a.root}")
    rows.sort(key=lambda r: r[0])
    if a.best_args:
        print(args_of(rows[0][5]))
        return
    if a.best_name:
        print(rows[0][1])
        return
    base = rows[0][5]["baseline_val"]
    print(f"VALIDATION ranking (test not used). Before alignment: macro-tier "
          f"{np.mean([base['per_tier'][f'TIER_{k}']['mae'] for k in (1, 2, 3)]):.4f}, "
          f"non-overlap {base['non_overlap']['mae']:.4f}\n")
    print(f"{'rank':>4} {'run':44s} {'score':>7} {'macro':>7} {'T1':>7} {'T2':>7} {'T3':>7} "
          f"{'nonov Δ':>8} {'ep':>3}  options")
    for i, (sc, d, macro, drift, v, j) in enumerate(rows, 1):
        t = [v["per_tier"][f"TIER_{k}"]["mae"] for k in (1, 2, 3)]
        print(f"{i:>4} {d:44s} {sc:7.4f} {macro:7.4f} {t[0]:7.4f} {t[1]:7.4f} {t[2]:7.4f} {drift:+8.4f} "
              f"{j['best_epoch']:>3}  {args_of(j)}")
    print(f"\nbest: {rows[0][1]}  ->  {args_of(rows[0][5])}")


if __name__ == "__main__":
    main()
