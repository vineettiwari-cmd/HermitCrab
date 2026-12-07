#!/usr/bin/env python3
"""Paired comparison of step-2 runs on the TEST set, per tier, with bootstrap CIs.

Every run saves test_predictions.csv with the same rows in the same order, so the
comparison is row-by-row (paired): same compositions, same labels, only the model differs.

Usage (from ~/material_discovery_gnn/scripts):
    python3 compare_runs.py label_alignnfid_s42 full_tierpred_alignnfid_s42 pred_latent_tierpred_alignnfid_s42
    python3 compare_runs.py --ref label_s42 full_t1pred_s42 full_tierpred_alignnfid_s42
The first run (or --ref) is the reference; every other run is compared against it.
Δ = run − reference (negative = run is better); * = 95 % CI excludes 0.
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

ROOT = os.path.expanduser("~/material_discovery_gnn/models/alignment")
ARGS_ROOT = [ROOT]


BASELINES = os.path.expanduser("~/material_discovery_gnn/models/baselines")


def load(run, root=None):
    """`run` is a run name under --root, a baseline name under models/baselines (e.g. magpie_gbm_fid_s42),
    or a path to any folder holding test_predictions.csv."""
    root = root or ARGS_ROOT[0]
    cands = [run, os.path.join(root, run), os.path.join(os.path.dirname(root.rstrip("/")), "baselines", run),
             os.path.join(BASELINES, run)]
    p = next((os.path.join(c, "test_predictions.csv") for c in cands
              if os.path.exists(os.path.join(c, "test_predictions.csv"))), os.path.join(root, run, "test_predictions.csv"))
    if not os.path.exists(p):
        sys.exit(f"missing {p}")
    return pd.read_csv(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--root", default=ROOT)
    args = ap.parse_args()
    ARGS_ROOT[0] = args.root
    ref = args.ref or args.runs[0]
    others = [r for r in args.runs if r != ref]
    R = load(ref)
    rng = np.random.default_rng(0)
    groups = {"all": np.ones(len(R), bool)}
    for t in sorted(R["tier"].unique()):
        groups[str(t)] = (R["tier"] == t).values
    if "has_teacher" in R:
        ht = R["has_teacher"].astype(str).str.lower().isin(["true", "1"]).values
        groups["with structure"] = ht
        groups["without structure"] = ~ht
    print(f"reference: {ref}   ({len(R):,} test rows)\n")
    print(f"{'group':22s} {'n':>7s} {'ref MAE':>8s} " + " ".join(f"{o[:34]:>48s}" for o in others))
    for g, m in groups.items():
        n = int(m.sum())
        e_ref = R["abs_err"].values[m]
        cells = []
        seed = int(rng.integers(1 << 30))           # same resamples for every compared run
        for o in others:
            O = load(o)
            if len(O) != len(R) or not np.allclose(O["target"].values, R["target"].values, atol=1e-6):
                sys.exit(f"{o}: rows differ from {ref}; cannot pair")
            e_o = O["abs_err"].values[m]
            d = e_o.mean() - e_ref.mean()
            if n > 1:
                r2, diff, bs = np.random.default_rng(seed), e_o - e_ref, []
                for _ in range(0, args.n, 100):           # chunks keep memory small for 60k rows
                    bs.append(diff[r2.integers(0, n, size=(100, n))].mean(1))
                lo, hi = np.percentile(np.concatenate(bs)[:args.n], [2.5, 97.5])
            else:
                lo = hi = float("nan")
            sig = "*" if (lo > 0 or hi < 0) else " "
            cells.append(f"{e_o.mean():.4f} Δ{d:+.4f} [{lo:+.4f},{hi:+.4f}]{sig} ({100 * d / e_ref.mean():+.1f}%)")
        print(f"{g:22s} {n:7,d} {e_ref.mean():8.4f} " + " ".join(f"{c:>48s}" for c in cells))


if __name__ == "__main__":
    main()
