#!/usr/bin/env python3
"""
EXPERIMENT B -- Is a fidelity-aware teacher worth building?  (cheap check
before writing Δ heads into ALIGNN or into step 2)

The question
------------
The frozen ALIGNN teacher predicts ONE bandgap per structure and is mostly
Tier-1 (GGA-like). The student already has three tier heads. L_pred can only
help the student on Tiers 2/3 if a FIDELITY-CORRECTED teacher is more accurate
there than the student itself. This script builds the corrected teachers
cheaply, from what step 1 already saved (teacher_pred and z_T per composition),
and compares them with the trained student on the SAME test rows.

Teacher variants, fitted separately for each tier
-------------------------------------------------
  teacher_raw      the frozen teacher prediction as is
  teacher_bias     + mean residual of that tier
  teacher_linear   a * pred + b
  teacher_dridge   pred + ridge([pred, z_T])         <- a linear Δ head
  teacher_dmlp     pred + MLP([pred, z_T])           <- a small nonlinear Δ head
Combinations with the student (what the student could gain from the teacher)
  blend            w * student + (1 - w) * best corrected teacher (w tuned)
  stack            ridge([student_pred, teacher_pred, z_T])

Where the corrections are fitted
--------------------------------
Default: on VALIDATION rows (--fit_on val). Both the teacher and the student
are out-of-sample there, exactly as they are on test, so the corrections are
honest. Hyperparameters and the blend weight come from 5-fold CV inside val.
Test rows are touched only once, for the final numbers. If a tier has fewer
than --min_fit rows with a teacher in val, train rows are used for that tier
(flagged in the output; teacher predictions on its own training compositions
are optimistic, so treat those numbers with care).

Student predictions are recomputed from the run's best.pt and checked against
the run's own test_predictions.csv (they must match).

Verdict rule (per tier)
-----------------------
  Δ heads WORTH BUILDING if the best corrected teacher beats the student by
  >= 0.03 eV MAE with a 95 % CI that excludes 0, OR the blend/stack improves
  the student by >= 0.02 eV with a CI that excludes 0, on Tier 2 or Tier 3.

Usage (from ~/material_discovery_gnn/scripts):
    python3 ../experiments/experiment_B_fidelity_delta/fidelity_delta_check.py --run full_t1pred_s42
Results: <BASE_DIR>/results/fidelity_delta/<run>/
"""
import os
import sys
import json
import time
import hashlib
import argparse
import importlib.util

import numpy as np
import pandas as pd
import torch

try:                                   # pandas' to_markdown needs 'tabulate'; fall back to plain text
    import tabulate  # noqa: F401
except ImportError:
    pd.DataFrame.to_markdown = lambda self, **kw: "```\n" + self.to_string(**kw) + "\n```"

TIERS = ["TIER_1", "TIER_2", "TIER_3"]


def find_scripts_dir(cli_value):
    cands = [cli_value] if cli_value else []
    here = os.path.dirname(os.path.abspath(__file__))
    cands += [os.getcwd(), here, os.path.join(here, ".."),
              os.path.expanduser("~/material_discovery_gnn/scripts")]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "step2_align_crabnet_to_alignn.py")):
            return os.path.abspath(c)
    sys.exit("Cannot find step2_align_crabnet_to_alignn.py. Run from your scripts folder or pass --scripts_dir.")


def load_step2(scripts_dir):
    spec = importlib.util.spec_from_file_location("s2", os.path.join(scripts_dir, "step2_align_crabnet_to_alignn.py"))
    s2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s2)
    return s2


@torch.no_grad()
def student_predictions(student, ds, s2, bs=4096):
    student.eval()
    out = []
    for i in range(0, len(ds.target), bs):
        e = torch.from_numpy(ds.elem[i:i + bs]).to(s2.DEVICE)
        f = torch.from_numpy(ds.frac[i:i + bs]).to(s2.DEVICE)
        m = torch.from_numpy(ds.mask[i:i + bs]).to(s2.DEVICE)
        t = torch.from_numpy(ds.tier[i:i + bs]).to(s2.DEVICE)
        # same mixed precision as step 2's evaluate(), so predictions match its test_predictions.csv
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=bool(getattr(s2, "USE_AMP", False)) and s2.DEVICE.type == "cuda"):
            _, p1, p2, p3 = student(e, f, m)
        sel = torch.stack([p1, p2, p3], 1).gather(1, t.unsqueeze(1)).squeeze(1)
        out.append((sel.float() * s2.BG_STD + s2.BG_MEAN).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def features(tp, Z, Zmean, Zstd):
    return np.hstack([tp[:, None], (Z - Zmean) / Zstd])


def fit_variants(tp, Z, y, s, Zmean, Zstd, seed, mlp_min=500):
    """Fit every teacher variant on (tp, Z, y). Returns predict functions and
    out-of-fold predictions (5-fold CV) for choosing the blend weight."""
    from sklearn.linear_model import RidgeCV, Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.model_selection import KFold
    X = features(tp, Z, Zmean, Zstd)
    alphas = np.logspace(-1, 5, 13)
    kf = KFold(5, shuffle=True, random_state=seed)

    def fit_one(name, idx):
        r = (y - tp)[idx]
        if name == "teacher_raw":
            return lambda tp_, X_, s_: tp_
        if name == "teacher_bias":
            b = float(np.median(r))                       # median: matches an MAE objective
            return lambda tp_, X_, s_: tp_ + b
        if name == "teacher_linear":
            from sklearn.linear_model import HuberRegressor   # robust fit: matches an MAE objective
            hr = HuberRegressor(epsilon=1.35, alpha=0.0, max_iter=500).fit(tp[idx, None], y[idx])
            a, b = float(hr.coef_[0]), float(hr.intercept_)
            return lambda tp_, X_, s_: a * tp_ + b
        if name == "teacher_dridge":
            m = RidgeCV(alphas=alphas).fit(X[idx], r)
            return lambda tp_, X_, s_: tp_ + m.predict(X_)
        if name == "teacher_dmlp":
            m = MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-3, learning_rate_init=1e-3, max_iter=400,
                             early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                             random_state=seed).fit(X[idx], r)
            return lambda tp_, X_, s_: tp_ + m.predict(X_)
        if name == "stack":
            S = np.hstack([s[:, None], X])
            m = RidgeCV(alphas=alphas).fit(S[idx], y[idx])
            return lambda tp_, X_, s_: m.predict(np.hstack([s_[:, None], X_]))
        raise ValueError(name)

    names = ["teacher_raw", "teacher_bias", "teacher_linear", "teacher_dridge"]
    if len(y) >= mlp_min:
        names.append("teacher_dmlp")
    names.append("stack")
    full, oof = {}, {}
    allidx = np.arange(len(y))
    for n in names:
        full[n] = fit_one(n, allidx)
        o = np.zeros(len(y))
        for tr, te in kf.split(X):
            o[te] = fit_one(n, tr)(tp[te], X[te], s[te])
        oof[n] = o
    return full, oof


def mae(p, y):
    return float(np.mean(np.abs(p - y)))


def boot_delta(err_a, err_b, n, seed):
    """CI of MAE(b) - MAE(a)."""
    rng = np.random.default_rng(seed)
    N = len(err_a)
    if N < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, N, size=(n, N))
    d = err_b[idx].mean(1) - err_a[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="full_t1pred_s42", help="alignment run folder under models/alignment")
    ap.add_argument("--scripts_dir", default=None)
    ap.add_argument("--fit_on", choices=["val", "train"], default="val")
    ap.add_argument("--eval_split", choices=["test", "val"], default="test",
                    help="val = decide on validation only: val compositions are split in two halves by a "
                         "hash; corrections are fitted on one half and scored on the other. Test is not "
                         "scored (use this for go/no-go decisions; keep test for the final table)")
    ap.add_argument("--min_fit", type=int, default=150, help="min rows with teacher per tier to fit on val")
    ap.add_argument("--max_fit", type=int, default=150000, help="subsample cap for fitting (Tier 1 is huge)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_packs", action="store_true",
                    help="write tier-specific corrected teacher predictions (teacher_pred_by_tier) into "
                         "models/alignment/teacher_embeddings_fidelity/ for a later step-2 run")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    s2 = load_step2(find_scripts_dir(args.scripts_dir))
    run_dir = os.path.join(s2.ALIGN_ROOT, args.run)
    print(f"teacher packs: {s2.TEACHER_EMB_DIR}")
    out_dir = os.path.join(s2.BASE_DIR, "results", "fidelity_delta",
                           args.run + ("_valgate" if args.eval_split == "val" else ""))
    os.makedirs(out_dir, exist_ok=True)

    # ---------------- student ----------------
    student, _ = s2.build_student_from_checkpoint(allow_extra_keys=True)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    student.load_state_dict(ck["student_state_dict"])
    student = student.to(s2.DEVICE)
    if "bandgap_stats" in ck:
        assert abs(ck["bandgap_stats"]["mean"] - s2.BG_MEAN) < 1e-6 and abs(ck["bandgap_stats"]["std"] - s2.BG_STD) < 1e-6
    print(f"student: {args.run} (best epoch {ck.get('epoch')})")

    # ---------------- data ----------------
    packs, ds = {}, {}
    cache = {}
    for sp in ("train", "val", "test"):
        packs[sp] = torch.load(os.path.join(s2.TEACHER_EMB_DIR, f"teacher_embeddings_{sp}.pt"),
                               map_location="cpu", weights_only=False)
        ds[sp] = s2.AlignmentDataset(sp, packs[sp], cache)
    Zall = packs["train"]["z_struct"].numpy().astype(np.float64)
    Zmean, Zstd = Zall.mean(0), Zall.std(0) + 1e-6

    def rows(sp, need_student):
        d = ds[sp]
        h = d.has_teacher
        ti = d.teacher_idx[h]
        out = {"tier": d.tier[h], "y": d.target[h].astype(np.float64),
               # fidelity-aware teacher: use the head of each row's own tier as the raw teacher prediction
               "tp": (packs[sp]["teacher_pred_by_tier"].numpy().astype(np.float64)[ti, d.tier[h]]
                      if "teacher_pred_by_tier" in packs[sp]
                      else packs[sp]["teacher_pred"].numpy().astype(np.float64)[ti]),
               "Z": packs[sp]["z_struct"].numpy().astype(np.float64)[ti],
               "comp": d.df[s2.COMPOSITION_COLUMN].astype(str).values[h]}
        if need_student:
            out["s"] = student_predictions(student, d, s2)[h]
        return out

    R = {sp: rows(sp, need_student=(sp != "train" or args.fit_on == "train")) for sp in ("train", "val", "test")}

    def subset(r, m):
        return {k: v[m] for k, v in r.items()}
    if args.eval_split == "val":
        # salted hash: independent of however the train/val/test split itself was hashed
        half = np.array([int(hashlib.sha256(("valgate-half|" + c).encode()).hexdigest(), 16) % 2
                         for c in R["val"]["comp"]]) == 0
        if half.all() or not half.any():
            sys.exit("--eval_split val: could not split validation compositions into two halves")
        R["fitpool"], R["eval"] = subset(R["val"], half), subset(R["val"], ~half)
        EVAL = "val half B"
        print(f"[eval_split val] fit on val half A ({half.sum():,} rows), score on val half B "
              f"({(~half).sum():,} rows); test is NOT scored")
    else:
        R["fitpool"], R["eval"] = R["val"], R["test"]
        EVAL = "test"

    # sanity: our student predictions must match the run's own test_predictions.csv
    tpc = os.path.join(run_dir, "test_predictions.csv")
    if os.path.exists(tpc):
        ref = pd.read_csv(tpc)
        mine = student_predictions(student, ds["test"], s2)
        if len(ref) == len(mine) and args.eval_split == "val":
            d = np.abs(ref["pred"].values - mine)
            ok = float(d.mean()) < 2e-3
            print(f"sanity: |student pred - test_predictions.csv| mean {d.mean():.2e} eV -> "
                  f"{'OK' if ok else 'MISMATCH'} (test errors not computed in --eval_split val)")
            if not ok:
                sys.exit("Student predictions do not reproduce the run's test_predictions.csv. Stopping.")
        elif len(ref) == len(mine):
            d = np.abs(ref["pred"].values - mine)
            same_rows = np.allclose(ref["target"].values, ds["test"].target, atol=1e-4)
            mae_ref = float(np.mean(np.abs(ref["pred"].values - ref["target"].values)))
            mae_me = float(np.mean(np.abs(mine - ds["test"].target)))
            # fp16 (AMP) on GPU gives tiny per-row differences; what matters is same rows and same accuracy
            ok = same_rows and float(d.mean()) < 2e-3 and abs(mae_ref - mae_me) < 1e-3
            print(f"sanity: |student pred - test_predictions.csv| mean {d.mean():.2e} eV, max {d.max():.2e} eV | "
                  f"test MAE {mae_me:.4f} vs run's {mae_ref:.4f} | same rows/targets: {same_rows} -> "
                  f"{'OK' if ok else 'MISMATCH -- wrong run or changed data'}")
            if not ok:
                sys.exit("Student predictions do not reproduce the run's test_predictions.csv. Stopping.")
        else:
            print(f"sanity: row count differs ({len(ref)} vs {len(mine)}); skipping exact check")

    # ---------------- per tier ----------------
    table, detail, verdicts = [], {}, {}
    test_corrected = {}
    chosen_models = {}
    for k, tname in enumerate(TIERS):
        te = R["eval"]["tier"] == k
        if te.sum() == 0:
            print(f"[{tname}] no {EVAL} rows with a teacher; skipped")
            continue
        src = "fitpool" if args.fit_on == "val" else "train"
        fm = R[src]["tier"] == k
        if src == "fitpool" and fm.sum() < args.min_fit:
            print(f"[{tname}] only {fm.sum()} val rows with teacher (< {args.min_fit}); fitting on TRAIN instead")
            src = "train"
            fm = R["train"]["tier"] == k
            if "s" not in R["train"]:
                R["train"]["s"] = student_predictions(student, ds["train"], s2)[ds["train"].has_teacher]
        idx = np.where(fm)[0]
        if len(idx) > args.max_fit:
            idx = np.sort(rng.choice(idx, args.max_fit, replace=False))
        F = {c: R[src][c][idx] for c in ("tp", "Z", "y", "s")}
        print(f"[{tname}] fitting corrections on {len(idx):,} {src} rows; evaluating on {te.sum():,} {EVAL} rows")
        full, oof = fit_variants(F["tp"], F["Z"], F["y"], F["s"], Zmean, Zstd, args.seed)

        # best corrected teacher by out-of-fold MAE; blend weight on the out-of-fold predictions
        tnames = [n for n in full if n.startswith("teacher_")]
        best_t = min(tnames, key=lambda n: mae(oof[n], F["y"]))
        ws = np.linspace(0, 1, 21)
        w = float(ws[np.argmin([mae(wi * F["s"] + (1 - wi) * oof[best_t], F["y"]) for wi in ws])])

        T = {c: R["eval"][c][te] for c in ("tp", "Z", "y", "s")}
        Xte = features(T["tp"], T["Z"], Zmean, Zstd)
        preds = {"student": T["s"]}
        for n, f in full.items():
            preds[n] = f(T["tp"], Xte, T["s"])
        preds["blend"] = w * T["s"] + (1 - w) * preds[best_t]
        test_corrected[k] = preds
        chosen_models[k] = (full[best_t], best_t)

        e_s = np.abs(preds["student"] - T["y"])
        for n, p in preds.items():
            e = np.abs(p - T["y"])
            lo, hi = boot_delta(e_s, e, args.bootstrap, args.seed) if n != "student" else (0.0, 0.0)
            table.append({"tier": tname, "variant": n, "n_test": int(te.sum()), "fit_on": src,
                          "n_fit": int(len(idx)), "MAE": mae(p, T["y"]), "bias": float(np.mean(p - T["y"])),
                          "delta_vs_student": mae(p, T["y"]) - mae(T["s"], T["y"]), "ci_low": lo, "ci_high": hi,
                          "oof_MAE_on_fit_rows": (mae(oof[n], F["y"]) if n in oof else
                                                  (mae(F["s"], F["y"]) if n == "student" else
                                                   mae(w * F["s"] + (1 - w) * oof[best_t], F["y"])))})
        detail[tname] = {"best_corrected_teacher": best_t, "blend_weight_on_student": w, "fit_on": src}

        tab = pd.DataFrame([r for r in table if r["tier"] == tname]).set_index("variant")
        bt, bl = tab.loc[best_t], tab.loc[["blend", "stack"]]
        t_gain = -bt["delta_vs_student"]
        t_sig = bt["ci_high"] < 0
        c_best = bl["delta_vs_student"].idxmin()
        c_gain = -bl.loc[c_best, "delta_vs_student"]
        c_sig = bl.loc[c_best, "ci_high"] < 0
        verdicts[tname] = {
            "student_MAE": float(tab.loc["student", "MAE"]), "raw_teacher_MAE": float(tab.loc["teacher_raw", "MAE"]),
            "best_corrected_teacher": best_t, "best_corrected_teacher_MAE": float(bt["MAE"]),
            "teacher_gain_over_student": float(t_gain), "teacher_gain_significant": bool(t_sig),
            "best_combination": c_best, "combination_MAE": float(bl.loc[c_best, "MAE"]),
            "combination_gain_over_student": float(c_gain), "combination_gain_significant": bool(c_sig),
            # L_pred / pseudo-labels can only help if the (corrected) teacher ALONE beats the student.
            # A blend/stack gain is an ensemble effect that needs a structure at inference time.
            "worth_building": bool(t_gain >= 0.03 and t_sig),
            "teacher_significantly_worse": bool(bt["ci_low"] > 0),
        }

    res = pd.DataFrame(table)
    res.to_csv(os.path.join(out_dir, "tier_comparison.csv"), index=False)

    # ---------------- optional: save tier-specific teacher predictions ----------------
    if args.save_packs:
        pdir = os.path.join(s2.ALIGN_ROOT, "teacher_embeddings_fidelity")
        os.makedirs(pdir, exist_ok=True)
        for sp in ("train", "val", "test"):
            pk = dict(packs[sp])
            tp = pk["teacher_pred"].numpy().astype(np.float64)
            Z = pk["z_struct"].numpy().astype(np.float64)
            X = features(tp, Z, Zmean, Zstd)
            by = np.stack([chosen_models[k][0](tp, X, np.zeros_like(tp)) if k in chosen_models else tp
                           for k in range(3)], 1)
            pk["teacher_pred_by_tier"] = torch.tensor(by, dtype=torch.float32)
            pk["fidelity_correction"] = {TIERS[k]: chosen_models[k][1] for k in chosen_models}
            pk["fidelity_correction_fit_on"] = {t: detail[t]["fit_on"] for t in detail}
            torch.save(pk, os.path.join(pdir, f"teacher_embeddings_{sp}.pt"))
        print(f"saved tier-specific teacher predictions to {pdir}")

    # ---------------- report ----------------
    L = [f"# Experiment B: fidelity-corrected teacher vs student ({args.run})", "",
         f"Scored on: {EVAL} (rows with a teacher structure only); MAE in eV; Δ = variant − student "
         "(negative = better than the student); 95 % paired-bootstrap CI.", ""]
    for tname in TIERS:
        sub = res[res.tier == tname]
        if sub.empty:
            continue
        d = detail[tname]
        L.append(f"## {tname}  (n_test={sub.n_test.iloc[0]:,}; corrections fitted on {d['fit_on']} "
                 f"n={sub.n_fit.iloc[0]:,}; blend weight on student w={d['blend_weight_on_student']:.2f})\n")
        show = sub[["variant", "MAE", "bias", "delta_vs_student", "ci_low", "ci_high", "oof_MAE_on_fit_rows"]].copy()
        L.append(show.round(4).to_markdown(index=False))
        L.append("")
    L.append("## Verdict\n")
    any_worth = False
    for tname, v in verdicts.items():
        if tname == "TIER_1":
            note = " (Tier 1 shown for reference; the decision rests on Tiers 2 and 3)"
        else:
            note = ""
            any_worth |= v["worth_building"]
        L.append(f"- **{tname}**{note}: student {v['student_MAE']:.4f} | raw teacher {v['raw_teacher_MAE']:.4f} | "
                 f"best corrected teacher ({v['best_corrected_teacher']}) {v['best_corrected_teacher_MAE']:.4f} "
                 f"(gain {v['teacher_gain_over_student']:+.4f}, "
                 f"{'significant' if v['teacher_gain_significant'] else ('teacher significantly WORSE' if v['teacher_significantly_worse'] else 'n.s.')}) | "
                 f"complementarity [needs a structure at inference]: ({v['best_combination']}) {v['combination_MAE']:.4f} "
                 f"(gain {v['combination_gain_over_student']:+.4f}, "
                 f"{'significant' if v['combination_gain_significant'] else 'n.s.'}) -> "
                 f"{'WORTH BUILDING' if v['worth_building'] else 'not worth it'}")
    L.append("")
    if any_worth:
        L.append("**DECISION: the teacher is a useful soft target.** On Tier 2/3 the (corrected) teacher alone beats "
                 "the student, so tier-matched L_pred or pseudo-labelling can add accuracy. With the fidelity-aware "
                 "ALIGNN this is automatic (teacher_pred_by_tier); for the old teacher rerun with --save_packs.")
    else:
        L.append("**DECISION: the teacher is NOT a useful soft target.** Even after fidelity correction it does not "
                 "beat the student on Tier 2/3, so L_pred / pseudo-labels cannot add accuracy. Any blend gain above "
                 "is an ensemble effect that needs a structure at inference. Rely on the representation losses "
                 "(Experiment A) or a different teacher.")
    L.append(f"\nRuntime {time.time() - t0:.0f}s. Full table: tier_comparison.csv")
    json.dump({"run": args.run, "fit_on": args.fit_on, "detail": detail, "verdicts": verdicts},
              open(os.path.join(out_dir, "verdict.json"), "w"), indent=2)
    rep = "\n".join(L)
    open(os.path.join(out_dir, "SUMMARY.md"), "w").write(rep)
    print("\n" + rep + f"\n\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
