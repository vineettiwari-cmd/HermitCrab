#!/usr/bin/env python3
"""
Diagnose why the stage-A CrabNet student scores MAE ~0.99 eV inside
step2_align_crabnet_to_alignn.py when it scored ~0.26 eV during stage-A training.

Run from the scripts folder (same folder as step2_align_crabnet_to_alignn.py):
    python3 diagnose_student_baseline.py

It does NOT train anything. It prints:
  1. what the checkpoint / config / property registry contain (looking for
     target normalisation statistics),
  2. whether the checkpoint weights load cleanly into step 2's model,
  3. how the raw head outputs relate to the true bandgaps on validation rows.

How to read section 3:
  * correlation high (r > 0.85) but slope/intercept far from 1/0
        -> SCALING problem: outputs are normalised; the fitted line gives the
           mean/std to undo.  Easy fix.
  * correlation low (r < 0.6)
        -> INPUT ENCODING problem: step 2 feeds the model differently from
           stage A (element numbering or fraction encoding).  Needs the
           stage-A training script to match.
"""
import os
import sys
import json
import importlib.util

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("s2", os.path.join(HERE, "step2_align_crabnet_to_alignn.py"))
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)

N_ROWS = 20000


def show(title):
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)


def short(obj, limit=2500):
    s = json.dumps(obj, indent=1, default=str) if not isinstance(obj, str) else obj
    return s if len(s) <= limit else s[:limit] + f"\n... [{len(s) - limit} more characters]"


# ---------------------------------------------------------------------------
show("1. CHECKPOINT / CONFIG / REGISTRY CONTENTS")
ckpt = torch.load(s2.STUDENT_CKPT, map_location="cpu", weights_only=False)
print("checkpoint file :", s2.STUDENT_CKPT)
print("top-level keys  :", list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt))
words = ("norm", "mean", "std", "scal", "stat", "target", "registry", "property", "element", "vocab", "frac")
for k, v in (ckpt.items() if isinstance(ckpt, dict) else []):
    if k in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict"):
        continue
    if any(w in k.lower() for w in words) or not torch.is_tensor(v):
        print(f"  {k}: {short(v, 800)}")

for path in (s2.STUDENT_CFG, os.path.join(s2.STUDENT_DIR, "crabnet_stageA_property_registry.json")):
    print("\n---", path)
    if os.path.exists(path):
        print(short(json.load(open(path))))
    else:
        print("  (not found)")

# ---------------------------------------------------------------------------
show("2. LOADING THE CHECKPOINT INTO STEP 2's MODEL")
student, d_model = s2.build_student_from_checkpoint(allow_extra_keys=True)
student.eval()
sd = ckpt.get("model_state_dict", ckpt)
print("checkpoint parameter names (first 12):")
for k in list(sd.keys())[:12]:
    print("   ", k, tuple(sd[k].shape))
emb = sd.get("encoder.element_embedding.weight")
if emb is not None:
    print(f"element embedding rows in checkpoint: {emb.shape[0]}  (step 2 expects {s2.VOCAB_SIZE})")

# ---------------------------------------------------------------------------
show(f"3. RAW OUTPUTS vs TRUE BANDGAP on {N_ROWS:,} validation rows")
df = pd.read_csv(s2.MASTER_FILES["val"], low_memory=False)
df[s2.TARGET_COLUMN] = pd.to_numeric(df[s2.TARGET_COLUMN], errors="coerce")
df["_tier"] = df[s2.TIER_COLUMN].map(lambda v: s2.TIER_MAP.get(str(v).strip().upper()))
df = df.dropna(subset=[s2.TARGET_COLUMN, "_tier", s2.FORMULA_COLUMN]).sample(
    n=min(N_ROWS, len(df)), random_state=0).reset_index(drop=True)
parsed = []
for f in df[s2.FORMULA_COLUMN]:
    try:
        parsed.append(s2.parse_formula(f))
    except Exception:
        parsed.append(None)
ok = np.array([p is not None for p in parsed])
df = df[ok].reset_index(drop=True)
parsed = [p for p in parsed if p is not None]
elem = torch.from_numpy(np.stack([p[0] for p in parsed]))
frac = torch.from_numpy(np.stack([p[1] for p in parsed]))
mask = torch.from_numpy(np.stack([p[2] for p in parsed]))
y = df[s2.TARGET_COLUMN].values.astype(np.float64)
tier = df["_tier"].values.astype(int)
print(f"rows used: {len(df):,} | target mean {y.mean():.3f} eV, std {y.std():.3f} eV, "
      f"fraction exactly 0: {(y == 0).mean():.2f}")

outs = {f"tier{i+1}_head": [] for i in range(3)}
outs.update({f"aux:{n}": [] for n in student.auxiliary_heads})
zs = []
with torch.no_grad():
    for i in range(0, len(df), 2048):
        z = student.encoder(elem[i:i + 2048], frac[i:i + 2048], mask[i:i + 2048])
        zs.append(z)
        for j, h in enumerate(student.bandgap_heads):
            outs[f"tier{j+1}_head"].append(h(z).squeeze(-1))
        for n, h in student.auxiliary_heads.items():
            outs[f"aux:{n}"].append(h(z).squeeze(-1))
outs = {k: torch.cat(v).numpy().astype(np.float64) for k, v in outs.items() if v}
sel = np.choose(tier, [outs["tier1_head"], outs["tier2_head"], outs["tier3_head"]])
outs = {"TIER-MATCHED (what step 2 uses)": sel, **outs}

print(f"\n{'output':34s} {'pred mean':>9s} {'pred std':>9s} {'r':>6s} {'raw MAE':>8s} "
      f"{'fit: y = a*pred + b':>22s} {'MAE after fit':>13s}")
for name, p in outs.items():
    r = float(np.corrcoef(p, y)[0, 1]) if p.std() > 0 else float("nan")
    a, b = np.polyfit(p, y, 1)
    print(f"{name:34s} {p.mean():9.3f} {p.std():9.3f} {r:6.3f} {np.abs(p - y).mean():8.3f} "
          f"{'a=%.3f b=%+.3f' % (a, b):>22s} {np.abs(a * p + b - y).mean():13.3f}")

print("\nper tier (tier-matched head):")
for t in range(3):
    m = tier == t
    if m.any():
        p = sel[m]
        print(f"  Tier {t+1}: n={m.sum():6d}  raw MAE={np.abs(p - y[m]).mean():.3f}  "
              f"r={np.corrcoef(p, y[m])[0, 1]:.3f}  pred mean={p.mean():.3f}  true mean={y[m].mean():.3f}")

z = torch.cat(zs)
print(f"\nembedding z: mean {z.mean():.3f}, std {z.std():.3f}, per-dim std mean {z.std(0).mean():.3f}")

sel_eV = sel * s2.BG_STD + s2.BG_MEAN if getattr(s2, "BG_STD", None) else None
if sel_eV is not None:
    print(f"\nAFTER step 2's conversion to eV (x {s2.BG_STD:.4f} + {s2.BG_MEAN:.4f}): "
          f"MAE = {np.abs(sel_eV - y).mean():.4f} eV, r = {np.corrcoef(sel_eV, y)[0, 1]:.3f}")
    for t in range(3):
        m = tier == t
        if m.any():
            print(f"  Tier {t+1}: MAE = {np.abs(sel_eV[m] - y[m]).mean():.4f} eV, "
                  f"bias = {(sel_eV[m] - y[m]).mean():+.4f} eV")

show("VERDICT")
if sel_eV is not None:
    mae_eV = float(np.abs(sel_eV - y).mean())
    if mae_eV < 0.35:
        print(f"FIXED: step 2 reproduces the stage-A student (MAE {mae_eV:.3f} eV on these rows; "
              f"stage-A validation was ~0.26 eV). Safe to run the distillation.")
    else:
        print(f"STILL WRONG: MAE {mae_eV:.3f} eV after conversion. Send this output.")
    sys.exit(0)
r_sel = float(np.corrcoef(sel, y)[0, 1])
a, b = np.polyfit(sel, y, 1)
if r_sel > 0.85 and (abs(a - 1) > 0.15 or abs(b) > 0.15):
    print(f"SCALING problem (r={r_sel:.2f}). Outputs follow the target but on another scale.\n"
          f"Undo with: eV = {a:.4f} * output {b:+.4f}   (send this output to finish the fix)")
elif r_sel > 0.85:
    print(f"Outputs look correctly scaled (r={r_sel:.2f}, slope {a:.2f}). The mismatch is elsewhere; "
          f"send this full output.")
else:
    print(f"INPUT ENCODING problem likely (r={r_sel:.2f}). The model does not recognise step 2's inputs.\n"
          f"Send this output AND scripts/train_crabnet_student_final.py so step 2 can match stage A exactly.")
