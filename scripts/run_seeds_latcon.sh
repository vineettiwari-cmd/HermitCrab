#!/usr/bin/env bash
# Runs the remaining step-2 jobs IN THE FOREGROUND (output visible) and prints the comparisons at the end.
#
#   1. fidelity-aware teacher, seeds 43 and 44:  label control + latcon (latent + contrastive, no L_pred)
#   2. ablation: latcon with the OLD (tier-blind, bandgap-only) teacher, seeds 42 43 44
#
# Finished runs (results.json present) are skipped, so it is safe to rerun after an interruption.
# Keep this terminal open. Each run takes ~10-15 min; all 7 runs ~1.5-2 h.
#
# Usage (from ~/material_discovery_gnn/scripts, with the alignn_train environment active):
#     bash run_seeds_latcon.sh
set -u
cd "$(dirname "$0")"
BASE=~/material_discovery_gnn
NEW_PACKS=$BASE/models/alignment/teacher_embeddings_alignn_fidelity
OLD_PACKS=$BASE/models/alignment/teacher_embeddings
LOGS=$BASE/logs
mkdir -p "$LOGS"
INHIBIT=""; systemd-inhibit --what=idle --why=check true >/dev/null 2>&1 && INHIBIT="systemd-inhibit --what=sleep:idle:handle-lid-switch --why=step2"

python3 -c "import torch" 2>/dev/null || { echo "torch not found: run 'conda activate alignn_train' first"; exit 1; }
if pgrep -f step2_align_crabnet_to_alignn.py > /dev/null; then
  echo "A step-2 run is already running (probably the earlier setsid loop):"
  pgrep -af step2_align_crabnet_to_alignn.py
  echo "Wait for it to finish, or stop it with:  pkill -f step2_align_crabnet_to_alignn.py"
  exit 1
fi

run () {   # run <run_name> <teacher_dir> <teacher_tag> <step2 args...>
  local name=$1 packs=$2 tag=$3; shift 3
  if [ -f "$BASE/models/alignment/$name/results.json" ]; then
    echo ">>> skip $name (already finished)"; return
  fi
  echo; echo "=================== $name   $(date '+%F %T') ==================="
  TEACHER_EMB_DIR="$packs" TEACHER_TAG="$tag" \
    $INHIBIT \
    python3 -u step2_align_crabnet_to_alignn.py "$@" --run_name "$name" 2>&1 \
    | tee "$LOGS/$name.log" \
    | grep --line-buffered -i -E "ALIGNMENT RUN|SELF-CHECK|>>> PHASE|^EPOCH|VAL TIER_3|NEW BEST|EARLY|best epoch|^TEST|Traceback|error"
  if [ ! -f "$BASE/models/alignment/$name/results.json" ]; then
    echo "!!! $name did not finish. Last lines of $LOGS/$name.log:"; tail -15 "$LOGS/$name.log"
    echo "!!! stopping here so the problem can be fixed first."; exit 1
  fi
}

# 1. fidelity-aware teacher, more seeds
for s in 43 44; do
  run "label_alignnfid_s$s"  "$NEW_PACKS" _alignnfid --ablation label --seed "$s"
  run "latcon_alignnfid_s$s" "$NEW_PACKS" _alignnfid --ablation full --lam_pred 0 --seed "$s"
done
# 2. same method, old teacher (ablation: is it the teacher or the losses?)
for s in 42 43 44; do
  run "latcon_oldteacher_s$s" "$OLD_PACKS" "" --ablation full --lam_pred 0 --seed "$s"
done

echo; echo "#################### COMPARISONS (test set, paired bootstrap) ####################"
for s in 42 43 44; do
  echo; echo "---- seed $s ----"
  python3 compare_runs.py "label_alignnfid_s$s" "latcon_alignnfid_s$s" "latcon_oldteacher_s$s" 2>&1 | tail -n +1
done
echo; echo "All done $(date '+%F %T')"
