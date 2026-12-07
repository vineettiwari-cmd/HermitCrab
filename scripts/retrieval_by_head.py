#!/usr/bin/env python3
"""Composition -> structure retrieval on the TEST split, measured through BOTH heads of each run.

  contrastive head : cosine(con_s(z), con_t(z_teacher))   -- what step 2 reports as test_retrieval
  latent head      : cosine(latent_proj(z), z_teacher)    -- the head FitNets-style runs actually train

A run whose contrastive heads were never trained (lam_contrast = 0, e.g. FitNets) is at chance on the
first measure by construction, so only the latent-head number is a fair comparison for it.
Candidates = all unique test compositions with a structure (same set as step 2). Chance top-1 = 1/N.

Each run is scored against the teacher it was trained with (read from its results.json); results are added
to models/alignment/retrieval_by_head.json (used by make_paper_figures.py).

Usage (alignn_train active, from ~/material_discovery_gnn/scripts):
    python3 retrieval_by_head.py final_best_s42 kdb_fitnets_new_s42 kdb_crd_new_s42
"""
import os
import sys
import json
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.expanduser("~/material_discovery_gnn")
os.environ.setdefault("TEACHER_EMB_DIR", os.path.join(BASE, "models", "alignment", "teacher_embeddings_alignn_fidelity"))

import torch                                   # noqa: E402
import torch.nn.functional as F                # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

spec = importlib.util.spec_from_file_location("s2", os.path.join(HERE, "step2_align_crabnet_to_alignn.py"))
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)


def ranks_of(S, T, chunk=2048):
    out = []
    for i in range(0, len(S), chunk):
        sim = S[i:i + chunk] @ T.T
        diag = sim[torch.arange(len(sim)), torch.arange(i, i + len(sim))].unsqueeze(1)
        out.append((sim > diag).sum(1) + 1)
    r = torch.cat(out).float()
    return {"top1": float((r <= 1).float().mean()), "top5": float((r <= 5).float().mean()),
            "top10": float((r <= 10).float().mean()), "mrr": float((1 / r).mean()), "median_rank": float(r.median())}


def load_teacher(emb_dir):
    packs = {sp: torch.load(os.path.join(emb_dir, f"teacher_embeddings_{sp}.pt"), map_location="cpu", weights_only=False)
             for sp in ("train", "test")}
    zmean = packs["train"]["z_struct"].mean(0, keepdim=True)
    zstd = packs["train"]["z_struct"].std(0, keepdim=True).clamp_min(1e-6)
    zt = ((packs["test"]["z_struct"] - zmean) / zstd).to(s2.DEVICE)
    ds = s2.AlignmentDataset("test", packs["test"], s2.load_parse_cache())
    return zt, Subset(ds, ds.unique_overlap_indices.tolist())


def main():
    runs = sys.argv[1:]
    if not runs:
        sys.exit(__doc__)
    student, d_model = s2.build_student_from_checkpoint(True)
    out_path = os.path.join(s2.ALIGN_ROOT, "retrieval_by_head.json")
    saved = json.load(open(out_path)) if os.path.exists(out_path) else {}
    cache = {}
    print(f"{'run':30s} {'head':12s} {'top1':>7s} {'top5':>7s} {'top10':>7s} {'MRR':>7s} {'median rank':>12s}")
    for run in runs:
        p = os.path.join(s2.ALIGN_ROOT, run, "best.pt")
        if not os.path.exists(p):
            print(f"{run:30s} best.pt not found")
            continue
        rj = os.path.join(s2.ALIGN_ROOT, run, "results.json")
        emb = (json.load(open(rj)).get("run", {}).get("teacher_emb_dir") if os.path.exists(rj) else None) \
            or os.environ["TEACHER_EMB_DIR"]
        if not os.path.exists(os.path.join(emb, "teacher_embeddings_test.pt")):
            emb = os.environ["TEACHER_EMB_DIR"]
        if emb not in cache:
            cache[emb] = load_teacher(emb)
        zt, sub = cache[emb]
        model = s2.AlignedStudent(student, d_model, zt.shape[1]).to(s2.DEVICE)
        ck = torch.load(p, map_location=s2.DEVICE, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        lam = ck.get("config", {}).get("lambdas", {})
        Sc, Tc, Sl, Tl = [], [], [], []
        with torch.no_grad():
            for b in DataLoader(sub, batch_size=512, shuffle=False, collate_fn=s2.collate, num_workers=0):
                elem, frac, mask, _, _, _, tidx = [x.to(s2.DEVICE) for x in b]
                z = model.student.encoder(elem, frac, mask).float()
                Sc.append(F.normalize(model.con_s(z).float(), dim=-1))
                Tc.append(F.normalize(model.con_t(zt[tidx]).float(), dim=-1))
                Sl.append(F.normalize(model.latent_proj(z).float(), dim=-1))
                Tl.append(F.normalize(zt[tidx].float(), dim=-1))
        rec = {"n": len(sub), "chance_top1": 1.0 / len(sub), "teacher_emb_dir": emb, "lambdas": lam}
        for head, S, T, key in (("contrastive", Sc, Tc, "contrast"), ("latent", Sl, Tl, "latent")):
            r = ranks_of(torch.cat(S), torch.cat(T))
            trained = not (lam and not lam.get(key, 1))
            rec[head] = dict(r, trained=trained)
            note = "" if trained else "  (head not trained: chance by construction)"
            print(f"{run:30s} {head:12s} {r['top1']:7.4f} {r['top5']:7.4f} {r['top10']:7.4f} {r['mrr']:7.4f} "
                  f"{r['median_rank']:12.0f}{note}")
        saved[run] = rec
    json.dump(saved, open(out_path, "w"), indent=1)
    print(f"\nsaved to {out_path}")


if __name__ == "__main__":
    main()
