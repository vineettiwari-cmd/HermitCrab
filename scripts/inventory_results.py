#!/usr/bin/env python3
"""Scan ~/material_discovery_gnn and list EVERY result we have, with its key numbers, in one markdown file.

    python3 inventory_results.py            -> prints it and writes ~/material_discovery_gnn/DATA_INVENTORY.md

Sections: data splits · teachers · teacher embedding packs · Experiment A (probes) · Experiment B
(teacher check) · step-2 runs (grouped by name, seeds, test per tier, retrieval, selection) · literature
baselines · Rubtsov benchmarks · figures already made · logs. Read-only: nothing is changed.
"""
import os
import re
import sys
import glob
import json
from collections import defaultdict

import numpy as np
import pandas as pd

BASE = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/material_discovery_gnn")
OUT = []


def w(s=""):
    OUT.append(s)


def table(rows, cols):
    if not rows:
        w("_none found_")
        w()
        return
    w("| " + " | ".join(cols) + " |")
    w("|" + "---|" * len(cols))
    for r in rows:
        w("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    w()


def f4(x):
    try:
        return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{float(x):.4f}"
    except Exception:
        return str(x)


def ms(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return ""
    return f"{np.mean(v):.4f}" + (f" ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else "")


def section(title, fn):
    w(f"## {title}")
    w()
    try:
        fn()
    except Exception as e:
        w(f"_could not read: {type(e).__name__}: {e}_")
        w()


# ------------------------------------------------------------------ data
def s_data():
    rows = []
    for p in sorted(glob.glob(os.path.join(BASE, "data", "splits", "*.csv"))):
        try:
            df = pd.read_csv(p, low_memory=False)
            tcol = next((c for c in df.columns if c.lower() in ("tier", "fidelity_tier", "fidelity")), None)
            tiers = df[tcol].astype(str).value_counts().to_dict() if tcol else {}
            ycol = next((c for c in df.columns if "band" in c.lower() and "gap" in c.lower()), None)
            extra = ""
            if ycol is not None:
                y = pd.to_numeric(df[ycol], errors="coerce")
                extra = f"max {y.max():.2f} eV; >15 eV: {(y > 15).sum()} rows"
            rows.append({"file": os.path.basename(p), "rows": f"{len(df):,}", "tiers": tiers, "target check": extra})
        except Exception as e:
            rows.append({"file": os.path.basename(p), "rows": f"error {e}"})
    table(rows, ["file", "rows", "tiers", "target check"])


# ------------------------------------------------------------------ teachers
def s_teachers():
    rows = []
    for d in sorted(glob.glob(os.path.join(BASE, "models", "alignn_teacher*"))):
        if not os.path.isdir(d):
            continue
        files = sorted(os.listdir(d))
        r = {"folder": os.path.basename(d), "files": ", ".join(files[:8]) + (" …" if len(files) > 8 else "")}
        for h in ("history.csv", "alignn_teacher_training_history.csv"):
            p = os.path.join(d, h)
            if os.path.exists(p):
                hh = pd.read_csv(p)
                r["epochs"] = len(hh)
                cols = [c for c in hh.columns if c.startswith("val_") and c.endswith("mae")]
                if cols:
                    best = hh[cols].min()
                    r["best val MAE"] = "; ".join(f"{c[4:-4]} {v:.4f}" for c, v in best.items())
        p = os.path.join(d, "metrics.json")
        if os.path.exists(p):
            m = json.load(open(p))
            flat = {k: v for k, v in m.items() if isinstance(v, (int, float))}
            r["metrics.json"] = ", ".join(f"{k} {v:.4g}" for k, v in list(flat.items())[:8])
        rows.append(r)
    table(rows, ["folder", "epochs", "best val MAE", "metrics.json", "files"])


def s_packs():
    rows = []
    for d in sorted(glob.glob(os.path.join(BASE, "models", "alignment", "teacher_embeddings*"))):
        r = {"pack folder": os.path.basename(d)}
        for sp in ("train", "val", "test"):
            p = os.path.join(d, f"teacher_embeddings_{sp}.pt")
            if os.path.exists(p):
                try:
                    import torch
                    pk = torch.load(p, map_location="cpu", weights_only=False)
                    r[sp] = f"{len(pk['composition_ids']):,} comps"
                    r["dim"] = pk["z_struct"].shape[1]
                    r["keys"] = ", ".join(k for k in pk.keys() if k not in ("z_struct",))[:80]
                except Exception as e:
                    r[sp] = f"present ({type(e).__name__})"
        rows.append(r)
    table(rows, ["pack folder", "train", "val", "test", "dim", "keys"])


# ------------------------------------------------------------------ experiments A / B
def s_expA():
    for f in sorted(glob.glob(os.path.join(BASE, "results", "structure_probes*", "probe_scores.csv"))):
        d = pd.read_csv(f)
        w(f"**{os.path.relpath(f, BASE)}**  (linear probes)")
        w()
        d = d[d["probe"] == "linear"] if "probe" in d else d
        piv = d.pivot_table(index="label", columns="representation", values="score")
        w("| label | " + " | ".join(piv.columns) + " |")
        w("|" + "---|" * (len(piv.columns) + 1))
        for lab, r in piv.iterrows():
            w(f"| {lab} | " + " | ".join(f4(v) for v in r.values) + " |")
        w()
    if not glob.glob(os.path.join(BASE, "results", "structure_probes*")):
        w("_none found_")
        w()


def s_expB():
    files = sorted(glob.glob(os.path.join(BASE, "results", "fidelity_delta", "*", "tier_comparison.csv")))
    for f in files:
        d = pd.read_csv(f)
        w(f"**{os.path.relpath(os.path.dirname(f), BASE)}**")
        w()
        cols = [c for c in ["tier", "variant", "MAE", "bias", "delta_vs_student", "ci_low", "ci_high"] if c in d]
        table([{c: (f4(r[c]) if isinstance(r[c], float) else r[c]) for c in cols} for _, r in d.iterrows()], cols)
        v = os.path.join(os.path.dirname(f), "verdict.json")
        if os.path.exists(v):
            w("verdict: `" + json.dumps(json.load(open(v)))[:400] + "`")
            w()
    if not files:
        w("_none found_")
        w()


# ------------------------------------------------------------------ step-2 runs
def s_runs():
    root = os.path.join(BASE, "models", "alignment")
    groups = defaultdict(dict)
    for p in glob.glob(os.path.join(root, "*", "results.json")):
        run = os.path.basename(os.path.dirname(p))
        m = re.match(r"(.+)_s(\d+)$", run)
        pre, seed = (m.group(1), int(m.group(2))) if m else (run, None)
        try:
            groups[pre][seed] = json.load(open(p))
        except Exception:
            pass
    rows = []
    for pre in sorted(groups):
        js = list(groups[pre].values())
        j0 = js[0]
        run = j0.get("run", {})
        lam = run.get("lambdas", {})
        t = [j.get("test", {}) for j in js]

        def g(k):
            out = []
            for x in t:
                try:
                    out.append(x["per_tier"][k]["mae"] if k.startswith("TIER") else x[k]["mae"])
                except Exception:
                    out.append(np.nan)
            return out
        ret = [j.get("test_retrieval", {}).get("top1") for j in js if j.get("test_retrieval")]
        rows.append({"run group": pre, "seeds": ",".join(str(s) for s in sorted(groups[pre], key=lambda x: x or 0)),
                     "pred mode": (run.get("pred_mode", "") if lam.get("pred") else "") or "", "λ lat/con/pred": f"{lam.get('latent', '')}/{lam.get('contrast', '')}/{lam.get('pred', '')}",
                     "teacher": run.get("teacher_tag", run.get("teacher", "")) or "",
                     "select": run.get("select_on", ""),
                     "all": ms(g("all")), "T1": ms(g("TIER_1")), "T2": ms(g("TIER_2")), "T3": ms(g("TIER_3")),
                     "with str.": ms(g("overlap")), "no str.": ms(g("non_overlap")),
                     "retr. top1": ms(ret)})
    w(f"{len(rows)} run groups, {sum(len(v) for v in groups.values())} runs. Test MAE in eV (mean ± sd over seeds).")
    w()
    table(rows, ["run group", "seeds", "pred mode", "λ lat/con/pred", "teacher", "select", "all", "T1", "T2", "T3",
                 "with str.", "no str.", "retr. top1"])


# ------------------------------------------------------------------ baselines / rubtsov
def s_baselines():
    root = os.path.join(BASE, "models", "baselines")
    p = os.path.join(root, "SUMMARY.md")
    if os.path.exists(p):
        w(open(p).read())
    else:
        w("_no SUMMARY.md_")
        w()


def s_rubtsov():
    p = os.path.join(BASE, "models", "rubtsov", "RUBTSOV_REPORT.md")
    if os.path.exists(p):
        txt = open(p).read()
        w(txt.split("\n", 1)[1] if txt.startswith("#") else txt)
    else:
        w("_no RUBTSOV_REPORT.md_")
    root = os.path.join(BASE, "models", "rubtsov")
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "*", "*", "results.json"))):
        j = json.load(open(d))
        rows.append({"benchmark": os.path.basename(os.path.dirname(os.path.dirname(d))),
                     "run": os.path.basename(os.path.dirname(d)), "val MAE": f4(j.get("val_mae")),
                     "test MAE": f4(j.get("test_mae")), "leak-free": f4(j.get("test_mae_leak_free"))})
    w(f"All {len(rows)} individual Rubtsov-benchmark runs:")
    w()
    table(rows, ["benchmark", "run", "val MAE", "test MAE", "leak-free"])


# ------------------------------------------------------------------ files
def s_files():
    rows = []
    for sub in ("figures", "logs", "results", "models/alignment", "models/baselines", "models/rubtsov"):
        d = os.path.join(BASE, sub)
        if os.path.isdir(d):
            n = sum(len(f) for _, _, f in os.walk(d))
            size = sum(os.path.getsize(os.path.join(a, x)) for a, _, fs in os.walk(d) for x in fs) / 1e9
            rows.append({"folder": sub, "files": f"{n:,}", "size (GB)": f"{size:.2f}"})
    table(rows, ["folder", "files", "size (GB)"])
    figs = sorted(glob.glob(os.path.join(BASE, "figures", "*.p*")))
    w("Figures/tables already generated: " + (", ".join(sorted({os.path.splitext(os.path.basename(f))[0] for f in figs})) or "none"))
    w()


def main():
    if not os.path.isdir(BASE):
        sys.exit(f"{BASE} not found")
    w("# Data inventory")
    w()
    w(f"Project: `{BASE}` — generated by inventory_results.py (read-only scan).")
    w()
    for title, fn in [("1. Data splits", s_data), ("2. Teacher models", s_teachers),
                      ("3. Teacher embedding packs", s_packs), ("4. Experiment A: structure probes", s_expA),
                      ("5. Experiment B: teacher vs student per tier", s_expB),
                      ("6. Step-2 distillation runs (every run on disk)", s_runs),
                      ("7. Literature baselines", s_baselines), ("8. Rubtsov et al. benchmarks", s_rubtsov),
                      ("9. Files on disk", s_files)]:
        section(title, fn)
    txt = "\n".join(OUT)
    out = os.path.join(BASE, "DATA_INVENTORY.md")
    open(out, "w").write(txt + "\n")
    print(txt)
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
