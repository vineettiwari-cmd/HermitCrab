#!/usr/bin/env bash
# Runs the four ablation presets with step2_align_crabnet_to_alignn.py for several seeds.
# Each run writes to models/alignment/<run name>/ and a log file in logs/.
# Re-running skips runs whose test results already exist.
#
# Old (tier-blind) ALIGNN teacher, as before:
#     bash run_distillation.sh                 # seeds 42 43 44
#     SEEDS="42" bash run_distillation.sh
# Fidelity-aware ALIGNN teacher:
#     export TEACHER_EMB_DIR=~/material_discovery_gnn/models/alignment/teacher_embeddings_alignn_fidelity
#     export TEACHER_TAG=_alignnfid
#     bash run_distillation.sh                 # runs: label_alignnfid_s42, full_tierpred_alignnfid_s42, ...
# Extra step-2 options for every run, e.g.:  EXTRA_ARGS="--select_on macro_tier" bash run_distillation.sh
set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="$SCRIPT_DIR/step2_align_crabnet_to_alignn.py"
SEEDS="${SEEDS:-42 43 44}"
TAG="${TEACHER_TAG:-}"
mkdir -p "$SCRIPT_DIR/logs"

# fidelity-aware packs carry teacher_pred_by_tier -> step 2 uses tier-matched L_pred on all tiers
PACK_DIR="${TEACHER_EMB_DIR:-$SCRIPT_DIR/../models/alignment/teacher_embeddings}"
BY_TIER=$(python3 -c "import torch,sys; p=torch.load('$PACK_DIR/teacher_embeddings_train.pt',map_location='cpu',weights_only=False); print(int('teacher_pred_by_tier' in p))" 2>/dev/null || echo 0)
PRED_SUFFIX="_t1pred"; [ "$BY_TIER" = "1" ] && PRED_SUFFIX="_tierpred"
echo ">>> teacher packs: $PACK_DIR | tier-matched L_pred: $BY_TIER | run tag: '${TAG}'"

for seed in $SEEDS; do
  for preset in label pred pred_latent full; do
    name="$preset"
    [ "$preset" != "label" ] && name="${preset}${PRED_SUFFIX}"
    name="${name}${TAG}_s${seed}"
    log="$SCRIPT_DIR/logs/${name}.log"
    if [ -f "$log" ] && grep -q "TEST all" "$log"; then
      echo ">>> skip ${name} (already finished)"; continue
    fi
    echo ">>> ${name}   $(date '+%F %T')"
    python3 "$SCRIPT" --ablation "$preset" --seed "$seed" ${EXTRA_ARGS:-} 2>&1 | tee "$log"
    grep -E "best epoch|TEST all|TEST TIER_3|retrieval" "$log" | tail -4
  done
done
echo "All runs finished $(date '+%F %T')"
