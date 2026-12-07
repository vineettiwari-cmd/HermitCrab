#!/usr/bin/env python3
"""
Publication figures, ONE chart per file, exactly the options selected on 4 Dec 2026.
Reads results only; writes to <base>/paper_figures/{main,SI,tables}/ plus figure_captions.md.

    python3 make_paper_figures.py                  # everything
    python3 make_paper_figures.py --only F2a F4b   # selected items (ids below)

MAIN TEXT
  F2a  relative improvement vs no-teacher CrabNet per tier + with/without structure  (plot 1, option C)
  F2b  Tier-3 parity, ours                                                             (plot 2, option A)
  F2c  Tier-3 cumulative absolute-error distribution, ours vs control                 (plot 2, option D)
  F2d  Tier-3 per-material |error|, control vs ours                                   (plot 2, option C)
  F3a  heatmap: loss x teacher x tier, Δ % vs control                                 (plot 3, option B)
  F3b  Tier-3 accuracy vs composition->structure retrieval (fresh-head control)       (plot 3, option D)
  F4a  absolute MAE vs Rubtsov imKT per benchmark                                     (plot 4, option A)
  F4b  Δ % vs imKT with paired 95 % CI                                                (plot 4, option B)
  F4c  decomposition of the gap: multi-fidelity CrabNet + distillation                (plot 4, option C)
  F5a  teacher vs student MAE per tier, both teachers                                 (plot 5, option A)
  F5b  teacher - student MAE per tier                                                 (plot 5, option B)
  T1   Table 1: literature baselines (CSV + LaTeX)                                    (plot 6, option C)
SUPPLEMENTARY
  S1   parity per tier (S1_tier1, S1_tier2, S1_tier3) · S2a ablation forest by tier · S2b ablation forest by structure
  S3   retrieval details · S4 structure probes · S5a/S5b teacher training · S6a/S6b/S6c step-2 curves
  S7   tuning grid · S8 baseline dot plot · tables TS1 (>15 eV sensitivity) TS2 (tuning, validation) TS3 (ablation)

Colours: Okabe-Ito colour-blind-safe palette; each method keeps one colour in every figure; ordered tiers use a
plasma-derived sequence. Every figure: PDF (vector, fonts embedded) + PNG 600 dpi, sized to npj column widths.
"""
import os
import re
import json
import glob
import argparse
import traceback

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import matplotlib.ticker as mticker                  # noqa: E402
from matplotlib.colors import TwoSlopeNorm           # noqa: E402
from matplotlib.patches import Patch                 # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402

# ------------------------------------------------------------------ style
MM = 1 / 25.4
W1, W15, W2 = 88 * MM, 120 * MM, 180 * MM
COL = {  # one colour per entity, everywhere (Okabe & Ito 2008, plus Tol indigo/olive for the teachers)
    "ours": "#D55E00", "ctrl": "#56B4E9", "stageA": "#999999", "imkt": "#009E73", "fitnets": "#0072B2",
    "crd": "#CC79A7", "kd": "#E69F00", "kd_all": "#8C510A", "teacher_new": "#332288", "teacher_old": "#999933",
    "fractions": "#C8C8C8", "improved": "#009E73", "worse": "#E69F00", "ink": "#1A1A1A", "ink2": "#5F5F5F",
    "grid": "#EBEBEB"}
TIERC = {"TIER_1": "#F89540", "TIER_2": "#CC4778", "TIER_3": "#5C01A6"}      # plasma: low -> high fidelity
TIERS = ["TIER_1", "TIER_2", "TIER_3"]
TL = {"TIER_1": "Tier 1 (GGA)", "TIER_2": "Tier 2", "TIER_3": "Tier 3 (HSE/mBJ)"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.8,
    "ytick.major.size": 2.8, "xtick.direction": "out", "ytick.direction": "out", "axes.edgecolor": COL["ink"],
    "axes.labelcolor": COL["ink"], "xtick.color": COL["ink"], "ytick.color": COL["ink"], "text.color": COL["ink"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
    "legend.handlelength": 1.4, "pdf.fonttype": 42, "svg.fonttype": "none", "lines.linewidth": 1.2,
    "savefig.dpi": 600, "figure.dpi": 150})
REF, OURS = "final_ctrl", "final_best"
SEEDS = (42, 43, 44)
CAPTIONS = {}


class Skip(Exception):
    pass


def fm(txt):
    """Typographic minus sign in numeric labels."""
    return txt.replace("-", "\u2212")


def ygrid(ax):
    ax.grid(axis="y", color=COL["grid"], lw=.5)
    ax.set_axisbelow(True)


def xgrid(ax):
    ax.grid(axis="x", color=COL["grid"], lw=.5)
    ax.set_axisbelow(True)


def save(fig, folder, stem, caption):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, stem + ".pdf"), bbox_inches="tight", pad_inches=.02)
    fig.savefig(os.path.join(folder, stem + ".png"), bbox_inches="tight", pad_inches=.02, dpi=600)
    plt.close(fig)
    CAPTIONS[stem] = caption
    print(f"  wrote {os.path.basename(folder)}/{stem}.pdf/.png")


# ------------------------------------------------------------------ data access
class D:
    def __init__(self, base):
        self.base = base
        self.align = os.path.join(base, "models", "alignment")
        self._pred = {}

    def res(self, run):
        p = os.path.join(self.align, run, "results.json")
        if not os.path.exists(p):
            raise Skip(f"{run} missing")
        return json.load(open(p))

    def pred(self, run):
        if run not in self._pred:
            for root in (self.align, os.path.join(self.base, "models", "baselines")):
                p = os.path.join(root, run, "test_predictions.csv")
                if os.path.exists(p):
                    self._pred[run] = pd.read_csv(p)
                    break
            else:
                raise Skip(f"{run}/test_predictions.csv missing")
        return self._pred[run]

    def has(self, run):
        return os.path.exists(os.path.join(self.align, run, "test_predictions.csv"))

    def seeds(self, prefix):
        return [s for s in SEEDS if self.has(f"{prefix}_s{s}")]


GROUPS = {"TIER_1": lambda d: (d["tier"] == "TIER_1").values, "TIER_2": lambda d: (d["tier"] == "TIER_2").values,
          "TIER_3": lambda d: (d["tier"] == "TIER_3").values,
          "with": lambda d: d["has_teacher"].astype(str).str.lower().isin(["true", "1"]).values,
          "without": lambda d: ~d["has_teacher"].astype(str).str.lower().isin(["true", "1"]).values}


def paired(Dd, run_prefix, ref_prefix=REF, n_boot=2000):
    seeds = [s for s in Dd.seeds(run_prefix) if Dd.has(f"{ref_prefix}_s{s}")]
    if not seeds:
        raise Skip(f"no common seeds for {run_prefix} vs {ref_prefix}")
    out, rng = {}, np.random.default_rng(0)
    for g, fn in GROUPS.items():
        diffs, refs, per, mo, mr = [], [], [], [], []
        for s in seeds:
            O, R = Dd.pred(f"{run_prefix}_s{s}"), Dd.pred(f"{ref_prefix}_s{s}")
            m = fn(R)
            diffs.append(O["abs_err"].values[m] - R["abs_err"].values[m])
            refs.append(R["abs_err"].values[m])
            mo.append(O["abs_err"].values[m].mean())
            mr.append(R["abs_err"].values[m].mean())
            per.append(100 * (mo[-1] / mr[-1] - 1))
        d, r = np.concatenate(diffs), np.concatenate(refs)
        bs = np.concatenate([d[rng.integers(0, len(d), size=(100, len(d)))].mean(1) for _ in range(n_boot // 100)])
        lo, hi = 100 * np.percentile(bs, [2.5, 97.5]) / r.mean()
        out[g] = dict(pct=100 * (np.mean(mo) / np.mean(mr) - 1), lo=lo, hi=hi, per=per, sig=bool(lo > 0 or hi < 0),
                      mae=np.mean(mo), mae_sd=np.std(mo, ddof=1) if len(mo) > 1 else 0., ref=np.mean(mr),
                      n_rows=int(m.sum()), n_seeds=len(seeds))
    return out


# ================================================================== FIG 2
def F2a(Dd, out):
    res = paired(Dd, OURS)
    keys = ["TIER_1", "TIER_2", "TIER_3", "with", "without"]
    labels = ["Tier 1 (GGA)", "Tier 2", "Tier 3 (HSE/mBJ)", "With crystal structure", "Without crystal structure"]
    colors = [TIERC["TIER_1"], TIERC["TIER_2"], TIERC["TIER_3"], "#0072B2", COL["stageA"]]
    fig, ax = plt.subplots(figsize=(W1, 58 * MM))
    y = np.array([5.2, 4.2, 3.2, 1.6, .6])
    for yi, k, c in zip(y, keys, colors):
        r = res[k]
        ax.barh(yi, r["pct"], .62, color=c, alpha=.9, lw=0)
        ax.plot([r["lo"], r["hi"]], [yi, yi], color=COL["ink"], lw=.8, solid_capstyle="butt")
        for e in (r["lo"], r["hi"]):
            ax.plot([e, e], [yi - .09, yi + .09], color=COL["ink"], lw=.8)
        ax.scatter(r["per"], np.full(len(r["per"]), yi + .2), s=7, facecolor="white", edgecolor=COL["ink"], lw=.6, zorder=4)
        txt = fm(f"{r['pct']:.1f}%") + ("" if r["sig"] else "  n.s.")
        ax.text(max(r["hi"], max(r["per"]), 0) + .25, yi, txt, va="center", ha="left", fontsize=6.5,
                fontweight="bold" if r["sig"] else "normal", color=COL["ink"])
    ax.axvline(0, color=COL["ink"], lw=.6)
    ax.axhline(2.4, color=COL["grid"], lw=.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    lo = min(min(res[k]["lo"] for k in keys), min(min(res[k]["per"]) for k in keys))
    hi = max(max(res[k]["hi"] for k in keys), max(max(res[k]["per"]) for k in keys), 0)
    ax.set_xlim(np.floor(lo - .5), hi + .3 * (hi - lo) + 1)
    ax.set_xlabel("Change in test MAE vs. CrabNet without teacher (%)")
    xgrid(ax)
    ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], color=COL["ink"], lw=.8, label="95% CI (paired bootstrap)"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=COL["ink"], ms=3.5, label="individual seeds")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=6)
    n = res["TIER_3"]["n_seeds"]
    save(fig, out, "Fig2a_relative_improvement",
         f"Change in test MAE of the distilled CrabNet relative to the identical CrabNet trained without a teacher, "
         f"per fidelity tier and for test compositions with and without a crystal structure. Bars: change of the "
         f"{n}-seed mean MAE; whiskers: paired bootstrap 95% CI over identical test rows (seeds pooled); open circles: "
         f"individual seeds. Tier 3: {res['TIER_3']['pct']:.1f}% ({res['TIER_3']['mae']:.3f} vs {res['TIER_3']['ref']:.3f} eV).")
    return res


def _tier3(Dd):
    seeds = Dd.seeds(OURS)
    B = [Dd.pred(f"{OURS}_s{s}") for s in seeds]
    C = [Dd.pred(f"{REF}_s{s}") for s in seeds]
    m3 = (B[0]["tier"] == "TIER_3").values
    return seeds, B, C, m3


def F2b(Dd, out):
    seeds, B, C, m3 = _tier3(Dd)
    y = B[0]["target"].values[m3]
    p = np.mean([b["pred"].values[m3] for b in B], 0)
    mae = np.abs(p - y).mean()
    r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    hi = np.ceil(max(np.percentile(y, 99.8), np.percentile(p, 99.8)) + .5)
    fig, ax = plt.subplots(figsize=(W1 * .78, W1 * .7))
    hb = ax.hexbin(y, p, gridsize=34, bins="log", mincnt=1, cmap="viridis", extent=(0, hi, 0, hi), lw=.05)
    ax.plot([0, hi], [0, hi], color=COL["ink"], lw=.7, ls=(0, (4, 2)))
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Reference HSE/mBJ band gap (eV)")
    ax.set_ylabel("Predicted band gap (eV)")
    ax.text(.05, .95, f"MAE = {mae:.3f} eV\n$R^2$ = {r2:.3f}\nn = {m3.sum():,}", transform=ax.transAxes, va="top",
            fontsize=6.5)
    cb = fig.colorbar(hb, ax=ax, shrink=.82, pad=.03)
    cb.set_label("Materials per bin", fontsize=6.5)
    cb.ax.minorticks_off()
    cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    cb.outline.set_linewidth(.5)
    out_n = int((np.maximum(y, p) > hi).sum())
    save(fig, out, "Fig2b_parity_tier3",
         f"Predicted vs reference Tier-3 (HSE/mBJ) band gaps for the distilled CrabNet on the test set "
         f"(predictions averaged over {len(seeds)} seeds). Dashed line: y = x. Colour: number of materials per hexagonal bin "
         f"(log scale)." + (f" {out_n} materials beyond {hi:.0f} eV not shown." if out_n else ""))


def F2c(Dd, out):
    seeds, B, C, m3 = _tier3(Dd)
    ab = np.concatenate([b["abs_err"].values[m3] for b in B])
    ac = np.concatenate([c["abs_err"].values[m3] for c in C])
    fig, ax = plt.subplots(figsize=(W1, 60 * MM))
    xmax = np.percentile(ac, 97.5)
    for d, c, lab in ((ac, COL["ctrl"], "CrabNet without teacher"), (ab, COL["ours"], "Distilled CrabNet (ours)")):
        s = np.sort(d)
        ax.plot(s, np.arange(1, len(s) + 1) / len(s), color=c, lw=1.4, label=lab)
    for q in (.5, .9):
        qc, qb = np.quantile(ac, q), np.quantile(ab, q)
        ax.plot([qb, qc], [q, q], color=COL["ink2"], lw=.6)
        ax.plot([qb], [q], "o", ms=3, color=COL["ours"])
        ax.plot([qc], [q], "o", ms=3, color=COL["ctrl"])
        ax.text(qc + .02 * xmax, q - .045, f"{int(q * 100)}th percentile: {qc:.2f} → {qb:.2f} eV", fontsize=6,
                color=COL["ink2"])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Absolute error, Tier 3 (eV)")
    ax.set_ylabel("Cumulative fraction of materials")
    ygrid(ax)
    xgrid(ax)
    ax.legend(loc="lower right")
    save(fig, out, "Fig2c_error_cdf_tier3",
         f"Cumulative distribution of absolute Tier-3 errors on the test set, distilled CrabNet vs CrabNet without "
         f"teacher ({len(seeds)} seeds pooled, {m3.sum():,} materials per seed). Markers: median and 90th percentile. "
         f"Median absolute error {np.median(ac):.3f} → {np.median(ab):.3f} eV.")


def F2d(Dd, out):
    seeds, B, C, m3 = _tier3(Dd)
    eb = np.mean([b["abs_err"].values[m3] for b in B], 0)
    ec = np.mean([c["abs_err"].values[m3] for c in C], 0)
    better = eb < ec
    lim = np.ceil(np.percentile(np.r_[eb, ec], 99.5) * 2) / 2
    fig, ax = plt.subplots(figsize=(W1 * .78, W1 * .72))
    ax.scatter(ec[~better], eb[~better], s=4, color=COL["worse"], alpha=.55, lw=0,
               label=f"Larger error with teacher ({(~better).mean():.0%})")
    ax.scatter(ec[better], eb[better], s=4, color=COL["improved"], alpha=.55, lw=0,
               label=f"Smaller error with teacher ({better.mean():.0%})")
    ax.plot([0, lim], [0, lim], color=COL["ink"], lw=.7, ls=(0, (4, 2)))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("|Error|, CrabNet without teacher (eV)")
    ax.set_ylabel("|Error|, distilled CrabNet (eV)")
    big = ec > np.percentile(ec, 90)
    ax.legend(loc="upper left", markerscale=2.5, handletextpad=.2)
    ax.text(.97, .03, f"Largest 10% of errors:\n{np.mean(eb[big] < ec[big]):.0%} reduced", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6, color=COL["ink2"])
    save(fig, out, "Fig2d_per_material_error_tier3",
         f"Per-material absolute Tier-3 test error without vs with the teacher (each error averaged over {len(seeds)} "
         f"seeds). Points below the diagonal improved with distillation: {better.mean():.0%} of {m3.sum():,} materials; "
         f"among the 10% largest errors, {np.mean(eb[big] < ec[big]):.0%} were reduced.")


# ================================================================== FIG 3
ABL = [("KD (Tier-1 output)", "kdb_kd_t1_new", "kdb_kd_t1_old", "kd"),
       ("KD (all fidelity outputs)", "kdb_kd_all_new", None, "kd_all"),
       ("CRD (contrastive only)", "kdb_crd_new", "kdb_crd_old", "crd"),
       ("FitNets (latent only)", "kdb_fitnets_new", "kdb_fitnets_old", "fitnets"),
       ("Ours (latent + contrastive)", OURS, "latcon_oldteacher", "ours")]


def ablation_table(Dd):
    rows = []
    for name, new, old, key in ABL:
        for teacher, pre in (("fidelity-aware", new), ("tier-blind", old)):
            if pre and Dd.seeds(pre):
                r = paired(Dd, pre)
                rows.append(dict(method=name, key=key, teacher=teacher, run=pre,
                                 **{f"{g}_{k}": r[g][k] for g in GROUPS for k in ("pct", "lo", "hi", "sig", "mae", "mae_sd")}))
    if not rows:
        raise Skip("no distillation-baseline runs (kdb_*)")
    return pd.DataFrame(rows)


def F3a(Dd, out, T):
    names = [n for n, *_ in ABL]
    M = np.full((len(names), 6), np.nan)
    S = np.zeros_like(M, dtype=bool)
    for _, r in T.iterrows():
        i = names.index(r["method"])
        off = 0 if r["teacher"] == "fidelity-aware" else 3
        for j, g in enumerate(TIERS):
            M[i, off + j], S[i, off + j] = r[f"{g}_pct"], r[f"{g}_sig"]
    lim = max(5, np.ceil(np.nanmax(np.abs(M))))
    fig, ax = plt.subplots(figsize=(W15, 60 * MM))
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad("#F4F4F4")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(6):
            v = M[i, j]
            ax.text(j, i, "n/a" if np.isnan(v) else fm(f"{v:+.1f}") + ("*" if S[i, j] else ""), ha="center", va="center",
                    fontsize=6.3, color=COL["ink2"] if np.isnan(v) else ("white" if abs(v) > .55 * lim else COL["ink"]))
    ax.set_xticks(range(6))
    ax.set_xticklabels(["Tier 1", "Tier 2", "Tier 3"] * 2)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(2.5, color="white", lw=4)
    for i in range(1, len(names)):
        ax.axhline(i - .5, color="white", lw=1)
    ax.xaxis.set_ticks_position("top")
    for x, t in ((1, "Fidelity-aware ALIGNN teacher"), (4, "Tier-blind ALIGNN teacher")):
        ax.text(x, -1.05, t, ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, shrink=.9, pad=.025)
    cb.set_label("\u0394MAE vs. no teacher (%)", fontsize=6.5)
    cb.outline.set_linewidth(.5)
    cb.ax.tick_params(labelsize=6)
    save(fig, out, "Fig3a_ablation_heatmap",
         "Change in test MAE (%) relative to CrabNet without teacher for each distillation objective (rows), teacher "
         "(column groups) and fidelity tier (columns); mean over 3 seeds. Blue: lower error. * paired bootstrap 95% CI "
         "excludes zero (seeds pooled). n/a: not run (the tier-blind teacher has no per-tier outputs). Bottom-right "
         "block: earlier run with the same losses (overall checkpoint selection).")


def F3b(Dd, out, T):
    p = os.path.join(Dd.base, "results", "structure_probes_alignnfid", "retrieval_control.json")
    if not os.path.exists(p):
        raise Skip(f"{p} missing (run probe_structure.py on the final students)")
    j = json.load(open(p))["retrieval_fresh_heads"]
    fig, ax = plt.subplots(figsize=(W1, 64 * MM))
    pts = [("CrabNet without teacher", 0.0, j.get(f"{REF}_s42", {}).get("top1"), "ctrl")]
    for _, r in T[T["teacher"] == "fidelity-aware"].iterrows():
        key = f"{r['run']}_s42"
        if key in j:
            pts.append((r["method"], r["TIER_3_pct"], j[key]["top1"], r["key"]))
    pts = [t for t in pts if t[2] is not None]
    if len(pts) < 2:
        raise Skip("fresh-head retrieval missing for the probed runs")
    for name, x, yv, key in pts:
        ax.scatter(x, yv, s=46 if key == "ours" else 30, color=COL[key], edgecolor="white", lw=.7, zorder=4)
        ax.annotate(name, (x, yv), xytext=(5, 4) if key != "ours" else (5, -9), textcoords="offset points",
                    fontsize=6.2, color=COL["ink"])
    for k, lab, ls in (("composition_fractions", "element fractions (no learning)", (0, (4, 2))),
                       ("stageA", "CrabNet stage A", (0, (1, 1.5)))):
        if k in j:
            ax.axhline(j[k]["top1"], color=COL["ink2"], lw=.7, ls=ls)
            ax.text(ax.get_xlim()[0] if False else .01, j[k]["top1"], f" {lab}: {j[k]['top1']:.3f}", fontsize=5.8,
                    color=COL["ink2"], va="bottom", transform=ax.get_yaxis_transform())
    ys = [t[2] for t in pts] + [j[k]["top1"] for k in ("composition_fractions", "stageA") if k in j]
    pad = .08 * (max(ys) - min(ys) + 1e-3)
    ax.set_ylim(min(ys) - pad, max(ys) + 2 * pad)
    ax.axvline(0, color=COL["grid"], lw=.8, zorder=0)
    ax.set_xlabel("Change in Tier-3 test MAE vs. no teacher (%)")
    ax.set_ylabel("Retrieval top-1 (fresh contrastive heads)")
    xs = [t[1] for t in pts]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 2.2)
    ygrid(ax)
    save(fig, out, "Fig3b_accuracy_vs_retrieval",
         "Tier-3 accuracy change (3-seed mean) vs composition-to-structure retrieval (seed 42) for each objective with the "
         "fidelity-aware teacher. Retrieval uses identical freshly trained contrastive heads on every representation, so "
         "values are comparable; the dashed line shows raw element fractions, indicating that most of the retrieval "
         "signal is composition identity.")


# ================================================================== FIG 4
def rub_pairs(Dd):
    root = os.path.join(Dd.base, "models", "rubtsov")
    benches = {}
    for bench, tier in (("ours_t3", "TIER_3"), ("ours_t2", "TIER_2")):
        d = os.path.join(root, bench)
        if not os.path.isdir(d):
            continue
        B = {}
        for p in glob.glob(os.path.join(d, "imkt_modernbert_s*", "test_predictions.csv")):
            B.setdefault("imkt", {})[int(re.search(r"_s(\d+)", p).group(1))] = pd.read_csv(p)["abs_err"].values
        for key, pre in (("ours", OURS), ("ctrl", REF)):
            for s in Dd.seeds(pre):
                df = Dd.pred(f"{pre}_s{s}")
                B.setdefault(key, {})[s] = df.loc[df["tier"] == tier, "abs_err"].values
        if "imkt" in B and "ours" in B:
            benches[bench] = (B, None)
    folds = sorted(glob.glob(os.path.join(root, "matbench_expt_gap_f*")))
    if folds:
        B, lf = {}, None
        for key, pre in (("imkt", "imkt_modernbert"), ("ours", "crabnet_final_best"), ("ctrl", "crabnet_final_ctrl")):
            for s in SEEDS:
                parts = [os.path.join(f, f"{pre}_s{s}", "test_predictions.csv") for f in folds]
                if all(os.path.exists(p) for p in parts):
                    dfs = [pd.read_csv(p) for p in parts]
                    B.setdefault(key, {})[s] = np.concatenate([x["abs_err"].values for x in dfs])
                    if lf is None and "leak_free" in dfs[0]:
                        lf = np.concatenate([x["leak_free"].astype(bool).values for x in dfs])
        if "imkt" in B and "ours" in B:
            benches["matbench"] = (B, lf)
    if not benches:
        raise Skip("no Rubtsov benchmark predictions (models/rubtsov)")
    return benches


def vs_ref(B, key, mask=None, n_boot=2000):
    rng = np.random.default_rng(0)
    seeds = [s for s in B[key] if s in B["imkt"]] or list(B[key])
    d, r, mo, mr = [], [], [], []
    for s in seeds:
        ref = B["imkt"].get(s, next(iter(B["imkt"].values())))
        o = B[key][s]
        m = np.ones(len(o), bool) if mask is None else mask
        if len(ref) != len(o):
            raise Skip("row mismatch between imKT and our predictions")
        d.append(o[m] - ref[m])
        r.append(ref[m])
        mo.append(o[m].mean())
        mr.append(ref[m].mean())
    d, r = np.concatenate(d), np.concatenate(r)
    bs = np.concatenate([d[rng.integers(0, len(d), size=(100, len(d)))].mean(1) for _ in range(n_boot // 100)])
    lo, hi = 100 * np.percentile(bs, [2.5, 97.5]) / r.mean()
    refs = [v[mask if mask is not None else slice(None)].mean() for v in B["imkt"].values()]
    return dict(pct=100 * (np.mean(mo) / np.mean(mr) - 1), lo=lo, hi=hi, mae=np.mean(mo),
                sd=np.std(mo, ddof=1) if len(mo) > 1 else 0., ref=np.mean(refs),
                ref_sd=np.std(refs, ddof=1) if len(refs) > 1 else 0.)


BLAB = {"ours_t3": "Our Tier 3\n(HSE/mBJ)", "ours_t2": "Our Tier 2", "matbench": "Matbench\nexpt_gap"}


def _rub(Dd):
    bench = rub_pairs(Dd)
    order = [b for b in ("ours_t3", "ours_t2", "matbench") if b in bench]
    R = {b: {k: vs_ref(bench[b][0], k) for k in ("ours", "ctrl") if k in bench[b][0]} for b in order}
    lf = {}
    if "matbench" in bench and bench["matbench"][1] is not None:
        lf = {k: vs_ref(bench["matbench"][0], k, bench["matbench"][1]) for k in ("ours", "ctrl")}
    return order, R, lf


def F4a(Dd, out, published):
    order, R, _ = _rub(Dd)
    fig, ax = plt.subplots(figsize=(W1, 66 * MM))
    x = np.arange(len(order))
    w = .26
    series = [("imkt", "Rubtsov et al. imKT", lambda b: (R[b]["ours"]["ref"], R[b]["ours"]["ref_sd"])),
              ("ctrl", "CrabNet without teacher", lambda b: (R[b]["ctrl"]["mae"], R[b]["ctrl"]["sd"])),
              ("ours", "Distilled CrabNet (ours)", lambda b: (R[b]["ours"]["mae"], R[b]["ours"]["sd"]))]
    top = 0
    for i, (k, lab, f) in enumerate(series):
        vals = [f(b) for b in order]
        xs = x + (i - 1) * w
        ax.bar(xs, [v for v, _ in vals], w * .92, yerr=[s for _, s in vals], color=COL[k], label=lab, lw=0,
               error_kw=dict(lw=.6, capsize=1.5, capthick=.6, ecolor=COL["ink"]))
        for xx, (v, s) in zip(xs, vals):
            ax.text(xx, v + s + .025 * max(v0 for v0, _ in vals), f"{v:.3f}", ha="center", va="bottom", fontsize=5.3, rotation=90, color=COL["ink"])
            top = max(top, v + s)
    if "matbench" in order and published:
        j = order.index("matbench")
        ax.plot([x[j] - 1.5 * w, x[j] + 1.5 * w], [published] * 2, color=COL["imkt"], lw=.9, ls=(0, (3, 1.5)))
        ax.text(x[j] + 1.55 * w, published, f"imKT,\npublished\n{published:.3f}", fontsize=5.3, va="center",
                color=COL["imkt"])
    ax.set_xticks(x)
    ax.set_xticklabels([BLAB[b] for b in order])
    ax.set_ylabel("Test MAE (eV)")
    ax.set_ylim(0, top * 1.22)
    ax.set_xlim(-.6, len(order) - .2)
    ygrid(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), ncol=1)
    save(fig, out, "Fig4a_vs_imkt_absolute",
         "Test MAE of Rubtsov et al.'s imKT (fine-tuned with the published recipe), CrabNet without teacher and the "
         "distilled CrabNet on our Tier-3 and Tier-2 test rows and on Matbench expt_gap (official 5-fold CV). Mean ± "
         f"s.d. over 3 seeds. Dashed line: imKT value published for Matbench expt_gap ({published:.3f} eV).")


def F4b(Dd, out):
    order, R, lf = _rub(Dd)
    fig, ax = plt.subplots(figsize=(W1, 56 * MM))
    y = np.arange(len(order))[::-1].astype(float)
    for k, dy, lab in (("ours", .14, "Distilled CrabNet (ours)"), ("ctrl", -.14, "CrabNet without teacher")):
        for j, b in enumerate(order):
            r = R[b][k]
            ax.plot([r["lo"], r["hi"]], [y[j] + dy] * 2, color=COL[k], lw=1.6, solid_capstyle="butt")
            ax.plot(r["pct"], y[j] + dy, "o", ms=4.8 if k == "ours" else 4, color=COL[k], mec="white", mew=.6,
                    label=lab if j == 0 else None)
            ax.text(r["lo"] - .5, y[j] + dy, fm(f"{r['pct']:.1f}%"), ha="right", va="center", fontsize=6,
                    color=COL["ink"], fontweight="bold" if k == "ours" else "normal")
    ax.axvline(0, color=COL["imkt"], lw=1)
    ax.text(0, y[0] + .55, "imKT", color=COL["imkt"], fontsize=6.3, ha="center", va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels([BLAB[b] for b in order])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    xmin = min(R[b][k]["lo"] for b in order for k in R[b])
    ax.set_xlim(np.floor(xmin - 6), 2)
    ax.set_ylim(y[-1] - .6, y[0] + .8)
    ax.set_xlabel("Change in test MAE vs. imKT (%)")
    xgrid(ax)
    ax.legend(loc="lower right", bbox_to_anchor=(1, .0))
    extra = (f" On the {int(lf['ours'].get('n', 0)) if False else ''}leak-free Matbench subset: ours "
             f"{lf['ours']['pct']:.1f}% [{lf['ours']['lo']:.1f}, {lf['ours']['hi']:.1f}]." if lf else "")
    save(fig, out, "Fig4b_vs_imkt_relative",
         "Change in test MAE relative to imKT on identical rows, with paired bootstrap 95% CI (3 seeds pooled; Matbench: "
         "5 folds × 3 seeds)." + extra)


def F4c(Dd, out):
    order, R, _ = _rub(Dd)
    fig, ax = plt.subplots(figsize=(W1, 60 * MM))
    x = np.arange(len(order))
    for j, b in enumerate(order):
        p1, p2 = R[b]["ctrl"]["pct"], R[b]["ours"]["pct"]
        ax.bar(x[j], p1, .56, color=COL["ctrl"], lw=0)
        ax.bar(x[j], p2 - p1, .56, bottom=p1, color=COL["ours"], lw=0)
        ax.text(x[j], p1 / 2, fm(f"{p1:.1f}"), ha="center", va="center", fontsize=6, color=COL["ink"])
        ax.text(x[j] + .31, (p1 + p2) / 2, fm(f"{p2 - p1:+.1f}"), ha="left", va="center", fontsize=6, color=COL["ours"])
        ax.text(x[j], p2 - .5, fm(f"{p2:.1f}%"), ha="center", va="top", fontsize=6.5, fontweight="bold")
    ax.axhline(0, color=COL["imkt"], lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([BLAB[b] for b in order])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Change in test MAE vs. imKT (%)")
    ax.set_ylim(min(R[b]["ours"]["pct"] for b in order) * 1.28, 1.5)
    ax.set_xlim(-.5, len(order) - .3)
    ygrid(ax)
    ax.legend(handles=[Patch(color=COL["ctrl"], label="Multi-fidelity CrabNet (no teacher)"),
                       Patch(color=COL["ours"], label="Added by distillation")], loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=1)
    save(fig, out, "Fig4c_vs_imkt_decomposition",
         "Decomposition of the improvement over imKT: the part achieved by multi-fidelity CrabNet without a teacher "
         "(light) and the additional part from distillation (dark); totals are the changes in Fig. 4b.")


# ================================================================== FIG 5
def _teacher_check(Dd, old_dir, new_dir):
    base = os.path.join(Dd.base, "results", "fidelity_delta")
    dfs = {}
    for k, d in (("old", old_dir), ("new", new_dir)):
        p = os.path.join(base, d, "tier_comparison.csv")
        if not os.path.exists(p):
            raise Skip(f"{p} missing; set --teacher_check_old/--teacher_check_new")
        dfs[k] = pd.read_csv(p).set_index(["tier", "variant"])
    return dfs


def F5a(Dd, out, old_dir, new_dir):
    dfs = _teacher_check(Dd, old_dir, new_dir)
    fig, ax = plt.subplots(figsize=(W1, 62 * MM))
    x = np.arange(3) * 1.3
    w = .22
    spec = [("old", "student", COL["ctrl"], .55, None), ("old", "teacher_raw", COL["teacher_old"], 1, "Tier-blind teacher"),
            ("new", "student", COL["ctrl"], 1, "Student (CrabNet)"), ("new", "teacher_raw", COL["teacher_new"], 1,
                                                                    "Fidelity-aware teacher")]
    offs = np.array([-1.6, -.6, .6, 1.6]) * w
    top = 0
    for (k, v, c, a, lab), o in zip(spec, offs):
        vals = [dfs[k].loc[(t, v), "MAE"] for t in TIERS]
        ax.bar(x + o, vals, w * .92, color=c, alpha=a, label=lab, lw=0)
        for xx, vv in zip(x + o, vals):
            ax.text(xx, vv + .015, f"{vv:.2f}", ha="center", va="bottom", fontsize=5.2, rotation=90)
        top = max(top, max(vals))
    ax.set_xticks(x)
    ax.set_xticklabels([TL[t] for t in TIERS])
    ax.tick_params(axis="x", length=0)
    for xx in x:
        ax.text(xx - 1.1 * w, -.1, "tier-\nblind", va="top", transform=ax.get_xaxis_transform(), ha="center", fontsize=5.3,
                color=COL["ink2"])
        ax.text(xx + 1.1 * w, -.1, "fidelity-\naware", va="top", transform=ax.get_xaxis_transform(), ha="center", fontsize=5.3,
                color=COL["ink2"])
    ax.set_ylabel("Validation MAE (eV)")
    ax.set_ylim(0, top * 1.2)
    ygrid(ax)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, columnspacing=1)
    save(fig, out, "Fig5a_teacher_vs_student",
         "Band-gap MAE of each ALIGNN teacher's own predictions and of the CrabNet student evaluated on the same "
         "validation materials (those with a crystal structure), for the tier-blind (left pair) and the fidelity-aware "
         "teacher (right pair).")


def F5b(Dd, out, old_dir, new_dir):
    dfs = _teacher_check(Dd, old_dir, new_dir)
    fig, ax = plt.subplots(figsize=(W1, 56 * MM))
    y = np.arange(3)[::-1].astype(float)
    h = .32
    cap = .3
    for k, dy, c, lab in (("old", h / 2, COL["teacher_old"], "Tier-blind teacher"),
                          ("new", -h / 2, COL["teacher_new"], "Fidelity-aware teacher")):
        for j, t in enumerate(TIERS):
            dv = dfs[k].loc[(t, "teacher_raw"), "MAE"] - dfs[k].loc[(t, "student"), "MAE"]
            lo, hi = dfs[k].loc[(t, "teacher_raw"), "ci_low"], dfs[k].loc[(t, "teacher_raw"), "ci_high"]
            ax.barh(y[j] + dy, np.clip(dv, -cap, cap), h * .92, color=c, lw=0, label=lab if j == 0 else None)
            if abs(dv) <= cap:
                ax.plot([lo, hi], [y[j] + dy] * 2, color=COL["ink"], lw=.6)
            right = dv > 0
            edge = (min(dv, cap) if dv > cap else max(dv, hi, 0)) if right else min(dv, lo, 0)
            if not right and edge - .01 < -.14:
                right, edge = True, max(hi, 0)
            ax.text(edge + (.012 if right else -.012), y[j] + dy, fm(f"{dv:+.2f}") + (" \u2192" if dv > cap else ""),
                    ha="left" if right else "right", va="center", fontsize=6, color=COL["ink"])
    ax.axvline(0, color=COL["ink"], lw=.6)
    ax.set_xlim(-.15, cap + .13)
    ax.set_yticks(y)
    ax.set_yticklabels([TL[t] for t in TIERS])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Teacher MAE − student MAE (eV)")
    ax.text(0, -.25, "← teacher more accurate", transform=ax.transAxes, fontsize=5.8, color=COL["ink2"])
    ax.text(1, -.25, "teacher less accurate →", transform=ax.transAxes, fontsize=5.8, color=COL["ink2"], ha="right")
    xgrid(ax)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    save(fig, out, "Fig5b_teacher_minus_student",
         "Difference between teacher and student MAE per tier (negative: the teacher is more accurate, i.e. has "
         "information to transfer). Whiskers: bootstrap 95% CI of the difference. \u2192 value exceeds the axis range.")


# ================================================================== TABLE 1
BASE_NAMES = {"crabnet_stageA": "CrabNet stage A", "roost_mf": "Roost", "magpie_gbm_fid": "Magpie + GBM (fidelity feature)",
              "delta_gbm": "Δ-learning (GBM)", "magpie_gbm_single": "Magpie + GBM (per tier)",
              "transfer_elemnet": "ElemNet transfer T1→Tk", "ar1_gp": "AR1 co-kriging GP", "magpie_rf_fid": "Magpie + RF",
              "elemnet_mf": "ElemNet", "dummy_tiermean": "Tier mean (dummy)",
              "ours": "Distilled CrabNet (ours)", "ctrl": "CrabNet without teacher (control)"}
BASE_REFS = {"crabnet_stageA": "Wang et al. 2021", "roost_mf": "Goodall & Lee 2020", "magpie_gbm_fid": "Ward et al. 2016",
             "delta_gbm": "Ramakrishnan et al. 2015", "magpie_gbm_single": "Ward et al. 2016",
             "transfer_elemnet": "Jha et al. 2019", "ar1_gp": "Pilania et al. 2017", "magpie_rf_fid": "Ward et al. 2016",
             "elemnet_mf": "Jha et al. 2018", "dummy_tiermean": "—", "ours": "this work", "ctrl": "this work"}


def baseline_frame(Dd):
    rows = []
    for p in glob.glob(os.path.join(Dd.base, "models", "baselines", "*", "results.json")):
        j = json.load(open(p))
        rows.append(dict(model=j["model"], seed=j["seed"], **{t: j["test"][t] for t in TIERS}, all=j["test"]["all"]))
    for pre, name in ((OURS, "ours"), (REF, "ctrl")):
        for s in Dd.seeds(pre):
            t = Dd.res(f"{pre}_s{s}")["test"]
            rows.append(dict(model=name, seed=s, **{k: t["per_tier"][k]["mae"] for k in TIERS}, all=t["all"]["mae"]))
    if not rows:
        raise Skip("no baselines")
    df = pd.DataFrame(rows).drop_duplicates(["model"] + TIERS)
    return df.groupby("model")[TIERS + ["all"]].agg(["mean", "std", "count"])


def T1(Dd, out):
    g = baseline_frame(Dd)
    best = {c: g[(c, "mean")].drop("dummy_tiermean", errors="ignore").idxmin() for c in TIERS + ["all"]}
    csv, tex = [], []
    for m in g.sort_values(("TIER_3", "mean")).index:
        cells = []
        for c in TIERS + ["all"]:
            mu, sd, n = g.loc[m, (c, "mean")], g.loc[m, (c, "std")], int(g.loc[m, (c, "count")])
            cells.append((f"{mu:.3f}" + (f" ± {sd:.3f}" if n > 1 and np.isfinite(sd) else ""), m == best[c]))
        csv.append(dict(model=BASE_NAMES.get(m, m), reference=BASE_REFS.get(m, ""),
                        **{(TL[c] if c in TL else "All"): s for c, (s, _) in zip(TIERS + ["all"], cells)}))
        tex.append(" & ".join([BASE_NAMES.get(m, m).replace("Δ", r"$\Delta$").replace("→", r"$\to$").replace("&", r"\&"),
                               BASE_REFS.get(m, "").replace("&", r"\&")] +
                              [(r"\textbf{" + s + "}" if b else s).replace("±", r"$\pm$") for s, b in cells]) + r" \\")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(csv).to_csv(os.path.join(out, "Table1_baselines.csv"), index=False)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Test MAE (eV) of composition-only models on identical test rows, mean $\pm$ s.d. over 3 seeds "
             r"(CrabNet stage A and the tier mean are deterministic). Best value per column in bold.}",
             r"\label{tab:baselines}", r"\begin{tabular}{llcccc}", r"\toprule",
             r"Model & Reference & Tier 1 (GGA) & Tier 2 & Tier 3 (HSE/mBJ) & All \\", r"\midrule"] + tex + \
            [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(out, "Table1_baselines.tex"), "w").write("\n".join(lines) + "\n")
    print("  wrote tables/Table1_baselines.csv/.tex")
    return g


# ================================================================== SUPPLEMENTARY
def S1(Dd, out):
    s = Dd.seeds(OURS)[0]
    d = Dd.pred(f"{OURS}_s{s}")
    for t, stem in zip(TIERS, ("S1a_parity_tier1", "S1b_parity_tier2", "S1c_parity_tier3")):
        sub = d[d["tier"] == t]
        hi = np.ceil(max(sub["target"].max(), sub["pred"].max()) + .5)
        fig, ax = plt.subplots(figsize=(W1 * .78, W1 * .7))
        hb = ax.hexbin(sub["target"], sub["pred"], gridsize=45, bins="log", mincnt=1, cmap="viridis",
                       extent=(0, hi, 0, hi), lw=.05)
        ax.plot([0, hi], [0, hi], color=COL["ink"], lw=.7, ls=(0, (4, 2)))
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Reference band gap, {TL[t]} (eV)")
        ax.set_ylabel("Predicted band gap (eV)")
        mae = sub["abs_err"].mean()
        ax.text(.05, .95, f"MAE = {mae:.3f} eV\nn = {len(sub):,}", transform=ax.transAxes, va="top", fontsize=6.5)
        he = sub[sub["target"] > 15]
        if len(he):
            ax.annotate(f"solid He ({len(he)})", (he["target"].median(), he["pred"].median()), xytext=(-46, 16),
                        textcoords="offset points", fontsize=5.8, color=COL["ink2"],
                        arrowprops=dict(arrowstyle="-", color=COL["ink2"], lw=.5))
        cb = fig.colorbar(hb, ax=ax, shrink=.82, pad=.03)
        cb.set_label("Materials per bin", fontsize=6.5)
        cb.ax.minorticks_off()
        cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        cb.outline.set_linewidth(.5)
        save(fig, out, stem, f"Parity plot for {TL[t]} test rows, distilled CrabNet (seed {s}); MAE {mae:.3f} eV.")


def _forest(T, out, groups, colors, labels, stem, caption, height):
    T = T.copy()
    T["label"] = T["method"] + np.where(T["teacher"] == "fidelity-aware", "", ", tier-blind teacher")
    order = sorted(T["label"], key=lambda l: (", tier-blind" in l, not l.startswith("Ours"), l))
    fig, ax = plt.subplots(figsize=(W1 * 1.15, height * MM))
    n = len(groups)
    offs = (np.arange(n) - (n - 1) / 2) * .22
    for i, lab in enumerate(order):
        r = T[T["label"] == lab].iloc[0]
        y = len(order) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - .5, y + .5, color="#F7F7F7", lw=0, zorder=0)
        for g, c, o in zip(groups, colors, offs):
            ax.plot([r[f"{g}_lo"], r[f"{g}_hi"]], [y + o] * 2, color=c, lw=1.1, solid_capstyle="butt")
            ax.plot(r[f"{g}_pct"], y + o, "o", ms=3.6, color=c, mfc=c if r[f"{g}_sig"] else "white", mew=.9)
    ax.axvline(0, color=COL["ink"], lw=.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order[::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-.6, len(order) - .4)
    ax.set_xlabel("Change in test MAE vs. CrabNet without teacher (%)")
    xgrid(ax)
    hs = [Line2D([], [], color=c, marker="o", ms=3.6, lw=1.1, label=l) for c, l in zip(colors, labels)]
    hs.append(Line2D([], [], color=COL["ink2"], marker="o", ms=3.6, mfc="white", lw=0, label="CI includes 0"))
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(hs))
    save(fig, out, stem, caption)


def S2(Dd, out, T):
    _forest(T, out, TIERS, [TIERC[t] for t in TIERS], ["Tier 1", "Tier 2", "Tier 3"], "S2a_ablation_forest_tiers",
            "Change in test MAE vs CrabNet without teacher for every distillation objective and teacher, per tier; paired "
            "bootstrap 95% CI on identical test rows, 3 seeds pooled. Open markers: CI includes zero.", 92)
    _forest(T, out, ["with", "without"], ["#0072B2", COL["stageA"]], ["with structure", "without structure"],
            "S2b_ablation_forest_structure",
            "As S2a, split into test compositions with and without a crystal structure.", 88)


def S3(Dd, out):
    p = os.path.join(Dd.align, "retrieval_by_head.json")
    if not os.path.exists(p):
        raise Skip("retrieval_by_head.json missing: run retrieval_by_head.py")
    j = json.load(open(p))
    nice = {OURS: ("Ours", "ours"), "kdb_crd_new": ("CRD", "crd"), "kdb_fitnets_new": ("FitNets", "fitnets"),
            "latcon_oldteacher": ("Ours, tier-blind teacher", "teacher_old"),
            "kdb_crd_old": ("CRD, tier-blind teacher", "teacher_old"),
            "kdb_fitnets_old": ("FitNets, tier-blind teacher", "teacher_old")}
    rows = []
    for run, rec in j.items():
        pre = re.match(r"(.+)_s(\d+)$", run).group(1)
        for h in ("contrastive", "latent"):
            if rec.get(h, {}).get("trained"):
                nm, key = nice.get(pre, (pre, "stageA"))
                rows.append(dict(method=f"{nm} ({h} head)", key=key, **{k: rec[h][k] for k in ("top1", "top5", "mrr")}))
    df = pd.DataFrame(rows)
    g = df.groupby(["method", "key"]).agg(["mean", "std"]).reset_index()
    g = g.sort_values(("top1", "mean"))
    fig, ax = plt.subplots(figsize=(W1 * 1.2, (len(g) * 8 + 20) * MM))
    y = np.arange(len(g))
    for i, (m, a, hatch) in enumerate((("top1", 1, None), ("top5", .45, None), ("mrr", .7, "////"))):
        ax.barh(y + (1 - i) * .27, g[(m, "mean")], .25, xerr=g[(m, "std")].fillna(0),
                color=[COL[k] for k in g["key"]], alpha=a, hatch=hatch, edgecolor="white", lw=0,
                error_kw=dict(lw=.5, ecolor=COL["ink"]))
    rc = os.path.join(Dd.base, "results", "structure_probes_alignnfid", "retrieval_control.json")
    note = ""
    if os.path.exists(rc):
        fr = json.load(open(rc))["retrieval_fresh_heads"].get("composition_fractions")
        if fr:
            ax.axvline(fr["top1"], color=COL["ink2"], lw=.7, ls=(0, (4, 2)))
            note = f" Dashed line: element fractions with a fresh contrastive head, top-1 {fr['top1']:.3f}."
    ax.set_yticks(y)
    ax.set_yticklabels(g["method"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Composition → structure retrieval, test set")
    xgrid(ax)
    ax.legend(handles=[Patch(color=COL["ink2"], alpha=1, label="top-1"), Patch(color=COL["ink2"], alpha=.45, label="top-5"),
                       Patch(facecolor=COL["ink2"], alpha=.7, hatch="////", edgecolor="white", label="MRR")],
              loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
    save(fig, out, "S3_retrieval",
         "Composition-to-structure retrieval through each run's own trained projection head (mean ± s.d. over 3 seeds; "
         "untrained heads omitted). Tier-blind-teacher runs are scored against that teacher's embeddings." + note)


def S4(Dd, out):
    newp = os.path.join(Dd.base, "results", "structure_probes_alignnfid", "probe_scores.csv")
    if not os.path.exists(newp):
        raise Skip(f"{newp} missing")
    d = pd.read_csv(newp)
    d = d[d["probe"] == "linear"]
    dl = os.path.join(os.path.dirname(newp), "deltas_vs_stageA.csv")
    sig = pd.read_csv(dl) if os.path.exists(dl) else None
    if sig is not None:
        sig = sig[sig["probe"] == "linear"].set_index(["label", "representation"])["significant"]
    oldp = os.path.join(Dd.base, "results", "structure_probes", "probe_scores.csv")
    old = None
    if os.path.exists(oldp):
        o = pd.read_csv(oldp)
        old = o[(o["probe"] == "linear") & (o["representation"] == "teacher_z")].set_index("label")["score"]
    reps = [("composition_fractions", "Element fractions", COL["fractions"]), ("stageA", "CrabNet stage A", COL["stageA"]),
            (f"{REF}_s42", "CrabNet without teacher", COL["ctrl"]), ("kdb_crd_new_s42", "CRD", COL["crd"]),
            ("kdb_fitnets_new_s42", "FitNets", COL["fitnets"]), (f"{OURS}_s42", "Distilled CrabNet (ours)", COL["ours"]),
            ("__old", "Tier-blind teacher", COL["teacher_old"]), ("teacher_z", "Fidelity-aware teacher", COL["teacher_new"])]
    reps = [r for r in reps if r[0] in set(d["representation"]) or (r[0] == "__old" and old is not None)]
    labels = [l for l in ["crystal_system", "spacegroup", "log2_Z", "mean_coordination", "log_volume_per_atom"]
              if l in set(d["label"])]
    nice = {"crystal_system": "Crystal\nsystem", "spacegroup": "Space\ngroup", "log2_Z": "log$_2$ Z",
            "mean_coordination": "Mean\ncoordination", "log_volume_per_atom": "log volume\nper atom"}
    piv = d.pivot_table(index="label", columns="representation", values="score")
    fig, ax = plt.subplots(figsize=(W2, 62 * MM))
    x = np.arange(len(labels))
    w = .8 / len(reps)
    for i, (r, lab, c) in enumerate(reps):
        vals = [(old.get(l, np.nan) if r == "__old" else piv.loc[l].get(r, np.nan)) for l in labels]
        xs = x + (i - (len(reps) - 1) / 2) * w
        ax.bar(xs, vals, w * .9, color=c, label=lab, lw=0)
        if sig is not None and r not in ("composition_fractions", "stageA", "teacher_z", "__old"):
            for xx, v, l in zip(xs, vals, labels):
                if sig.get((l, r), False):
                    ax.text(xx, v + .01, "*", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([nice[l] for l in labels])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Linear-probe score (accuracy or $R^2$)")
    ax.set_ylim(0, 1)
    ygrid(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, out, "S4_structure_probes",
         "Linear probes predicting crystal-structure properties from each frozen representation (fitted on training "
         "compositions, scored on the test set). * significant improvement over CrabNet stage A (bootstrap 95% CI). "
         "Accuracy for crystal system and space group, R² otherwise. Tier-blind teacher: probe of the earlier teacher "
         "embedding.")


def S5(Dd, out):
    p = os.path.join(Dd.base, "models", "alignn_teacher_fidelity", "history.csv")
    if not os.path.exists(p):
        raise Skip("teacher history missing")
    h = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(W1, 58 * MM))
    for t in TIERS:
        if f"val_{t}_mae" in h:
            ax.plot(h["epoch"], h[f"val_{t}_mae"], color=TIERC[t], marker="o", ms=2.6, lw=1.1, label=TL[t])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MAE (eV)")
    ygrid(ax)
    ax.legend(loc="upper right")
    save(fig, out, "S5a_teacher_training_bandgap", "Validation band-gap MAE per tier during training of the "
         "fidelity-aware ALIGNN teacher.")
    aux = [c for c in h.columns if c.startswith("val_aux_")]
    if aux:
        fig, ax = plt.subplots(figsize=(W1, 58 * MM))
        for c, col in zip(aux, ["#0072B2", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]):
            ax.plot(h["epoch"], h[c], color=col, marker="o", ms=2.6, lw=1.1,
                    label=c.replace("val_aux_", "").replace("_acc", " (accuracy)").replace("_r2", " ($R^2$)").replace("_", " "))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation score")
        ygrid(ax)
        ax.legend(loc="lower right")
        save(fig, out, "S5b_teacher_training_aux", "Validation scores of the teacher's structural auxiliary heads.")


def S6(Dd, out):
    s = Dd.seeds(OURS)[0]
    H = {k: pd.read_csv(os.path.join(Dd.align, f"{k}_s{s}", "history.csv")) for k in (REF, OURS)}
    mets = [("val_mae_tier_3", "Validation Tier-3 MAE (eV)", (REF, OURS), "S6a_step2_val_tier3"),
            ("val_mae_nonoverlap", "Validation MAE, no structure (eV)", (REF, OURS), "S6b_step2_val_nostructure"),
            ("val_latent_cos", "Cosine similarity to teacher embedding", (OURS,), "S6c_step2_latent_cosine")]
    for m, lab, who, stem in mets:
        fig, ax = plt.subplots(figsize=(W1, 54 * MM))
        drawn = False
        for k in who:
            if m in H[k]:
                c = COL["ours"] if k == OURS else COL["ctrl"]
                ax.plot(H[k]["epoch"], H[k][m], color=c, lw=1.1,
                        label="Distilled CrabNet (ours)" if k == OURS else "CrabNet without teacher")
                be = Dd.res(f"{k}_s{s}").get("best_epoch")
                if be in set(H[k]["epoch"]):
                    ax.plot(be, H[k].loc[H[k]["epoch"] == be, m].values[0], "o", mfc="white", mec=c, ms=4.5, mew=1)
                drawn = True
        if not drawn:
            plt.close(fig)
            continue
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.set_ylabel(lab)
        ygrid(ax)
        ax.legend(loc="best")
        save(fig, out, stem, f"{lab} during step-2 training (seed {s}). Open circle: checkpoint selected by the guarded "
             "validation score.")


def S7(Dd, out):
    rows = []
    for p in glob.glob(os.path.join(Dd.align, "tune_lc_*", "results.json")):
        j = json.load(open(p))
        v = j.get("val_at_best")
        if not v:
            continue
        lam = j["run"]["lambdas"]
        macro = np.mean([v["per_tier"][t]["mae"] for t in TIERS])
        drift = v["non_overlap"]["mae"] - j["baseline_val"]["non_overlap"]["mae"]
        rows.append(dict(L=lam["latent"], C=lam["contrast"], score=macro + 2 * max(0, drift)))
    if not rows:
        raise Skip("no tune_lc_* runs")
    piv = pd.DataFrame(rows).pivot_table(index="L", columns="C", values="score")
    fig, ax = plt.subplots(figsize=(W1 * .9, 60 * MM))
    im = ax.imshow(piv.values, cmap="viridis", origin="lower", aspect="auto")
    best = np.unravel_index(np.nanargmin(piv.values), piv.shape)
    mid = np.nanmean(piv.values)
    for i in range(piv.shape[0]):
        for k in range(piv.shape[1]):
            v = piv.values[i, k]
            ax.text(k, i, f"{v:.4f}" + ("\n(selected)" if (i, k) == best else ""), ha="center", va="center", fontsize=6,
                    color="white" if v < mid else COL["ink"])
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels(piv.index)
    ax.set_xlabel("Contrastive weight λ$_{con}$")
    ax.set_ylabel("Latent weight λ$_{lat}$")
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, pad=.03)
    cb.set_label("Guarded validation score (eV)", fontsize=6.5)
    cb.outline.set_linewidth(.5)
    save(fig, out, "S7_tuning_grid", "Guarded validation score (mean of tier MAEs plus a penalty if materials without a "
         "structure get worse) over the latent × contrastive weight grid, seed 42; lower is better.")


def S8(Dd, out, g):
    g = g.drop("dummy_tiermean", errors="ignore")
    order = g.sort_values(("TIER_3", "mean"), ascending=False).index
    fig, ax = plt.subplots(figsize=(W1 * 1.15, (len(order) * 6 + 18) * MM))
    for i, m in enumerate(order):
        if i % 2 == 0:
            ax.axhspan(i - .5, i + .5, color="#F7F7F7", lw=0, zorder=0)
        for t, o in zip(TIERS, (-.2, 0, .2)):
            mu, sd = g.loc[m, (t, "mean")], g.loc[m, (t, "std")]
            sd = sd if np.isfinite(sd) else 0
            ax.plot([mu - sd, mu + sd], [i + o] * 2, color=TIERC[t], lw=1)
            ax.plot(mu, i + o, "o", ms=4 if m == "ours" else 3.2, color=TIERC[t], mec="white", mew=.5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([BASE_NAMES.get(m, m) for m in order])
    for lab in ax.get_yticklabels():
        if lab.get_text().startswith("Distilled"):
            lab.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-.6, len(order) - .4)
    ax.set_xlabel("Test MAE (eV)")
    xgrid(ax)
    ax.legend(handles=[Line2D([], [], color=TIERC[t], marker="o", ms=3.4, lw=1, label=TL[t]) for t in TIERS],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    save(fig, out, "S8_baselines", "Test MAE of all composition-only models per tier (mean ± s.d. over 3 seeds), sorted "
         "by Tier-3 MAE. The tier-mean dummy is omitted (Table 1).")


def TS(Dd, out, T):
    os.makedirs(out, exist_ok=True)
    rows = []
    for s in Dd.seeds(OURS):
        b, c = Dd.pred(f"{OURS}_s{s}"), Dd.pred(f"{REF}_s{s}")
        for name, m in (("all rows", np.ones(len(b), bool)), ("without >15 eV rows", (b["target"] <= 15).values)):
            for t in TIERS:
                k = m & (b["tier"] == t).values
                rows.append(dict(seed=s, subset=name, tier=t, n=int(k.sum()), ours=b["abs_err"][k].mean(),
                                 control=c["abs_err"][k].mean()))
    df = pd.DataFrame(rows)
    df["delta_pct"] = 100 * (df["ours"] / df["control"] - 1)
    df.round(4).to_csv(os.path.join(out, "TableS1_high_gap_sensitivity.csv"), index=False)
    rows = []
    for p in glob.glob(os.path.join(Dd.align, "tune_*", "results.json")):
        j = json.load(open(p))
        v = j.get("val_at_best")
        if not v:
            continue
        lam, run = j["run"]["lambdas"], j["run"]
        t = [v["per_tier"][k]["mae"] for k in TIERS]
        drift = v["non_overlap"]["mae"] - j["baseline_val"]["non_overlap"]["mae"]
        rows.append(dict(run=os.path.basename(os.path.dirname(p)), lam_latent=lam["latent"], lam_contrast=lam["contrast"],
                         lam_pred=lam["pred"], pred_mode=run.get("pred_mode") if lam["pred"] else "",
                         pred_cap=run.get("pred_cap") if lam["pred"] else "", lam_anchor=run.get("lam_anchor", 0),
                         val_T1=t[0], val_T2=t[1], val_T3=t[2], val_macro=np.mean(t), nonstructure_drift=drift,
                         score=np.mean(t) + 2 * max(0, drift), best_epoch=j["best_epoch"]))
    if rows:
        pd.DataFrame(rows).sort_values("score").round(4).to_csv(os.path.join(out, "TableS2_tuning_validation.csv"),
                                                                 index=False)
    if T is not None:
        T.drop(columns=["key"]).round(4).to_csv(os.path.join(out, "TableS3_distillation_ablation.csv"), index=False)
    print("  wrote tables/TableS1-S3 (CSV)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=os.path.expanduser("~/material_discovery_gnn"))
    ap.add_argument("--out", default=None, help="default <base>/paper_figures")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--teacher_check_old", default="full_t1pred_s42")
    ap.add_argument("--teacher_check_new", default="label_s42_valgate")
    ap.add_argument("--imkt_published", type=float, default=0.312)
    a = ap.parse_args()
    root = a.out or os.path.join(a.base, "paper_figures")
    MAIN, SI, TAB = (os.path.join(root, x) for x in ("main", "SI", "tables"))
    Dd = D(a.base)
    want = set(a.only) if a.only else None

    def run(name, fn, *args):
        if want and name not in want:
            return None
        print(f"[{name}]")
        try:
            return fn(*args)
        except Skip as e:
            print(f"  skipped: {e}")
        except Exception:
            print("  FAILED:")
            traceback.print_exc()
        return None

    try:
        T = ablation_table(Dd)
    except Skip as e:
        print(f"[ablation] {e}")
        T = None
    run("F2a", F2a, Dd, MAIN)
    run("F2b", F2b, Dd, MAIN)
    run("F2c", F2c, Dd, MAIN)
    run("F2d", F2d, Dd, MAIN)
    if T is not None:
        run("F3a", F3a, Dd, MAIN, T)
        run("F3b", F3b, Dd, MAIN, T)
    run("F4a", F4a, Dd, MAIN, a.imkt_published)
    run("F4b", F4b, Dd, MAIN)
    run("F4c", F4c, Dd, MAIN)
    run("F5a", F5a, Dd, MAIN, a.teacher_check_old, a.teacher_check_new)
    run("F5b", F5b, Dd, MAIN, a.teacher_check_old, a.teacher_check_new)
    g = run("T1", T1, Dd, TAB)
    run("S1", S1, Dd, SI)
    if T is not None:
        run("S2", S2, Dd, SI, T)
    run("S3", S3, Dd, SI)
    run("S4", S4, Dd, SI)
    run("S5", S5, Dd, SI)
    run("S6", S6, Dd, SI)
    run("S7", S7, Dd, SI)
    if g is not None:
        run("S8", S8, Dd, SI, g)
    run("TS", TS, Dd, TAB, T)
    if CAPTIONS:
        cp = os.path.join(root, "figure_captions.md")
        if want and os.path.exists(cp):          # --only: keep the captions of figures not re-made
            old = re.findall(r"\*\*(\S+)\*\*  \n(.*)", open(cp).read())
            for k, v in old:
                CAPTIONS.setdefault(k, v)
        lines = ["# Draft figure captions (numbers filled from the data)", ""]
        for stem in sorted(CAPTIONS, key=lambda s: (s[0] != "F", s)):
            lines += [f"**{stem}**  ", CAPTIONS[stem], ""]
        open(os.path.join(root, "figure_captions.md"), "w").write("\n".join(lines))
        print(f"  wrote figure_captions.md ({len(CAPTIONS)} captions)")
    print(f"\n-> {root}")


if __name__ == "__main__":
    main()
