#!/usr/bin/env bash
# Standard KNOWLEDGE-DISTILLATION baselines, run through the same step-2 code (same student, data, schedule,
# checkpoint selection), so the only thing that changes is the distillation loss:
#
#   kd_t1       response-based KD (Hinton 2015): match the teacher's Tier-1 bandgap prediction     lam_pred only
#   kd_all      response-based KD on all three teacher fidelity heads (fidelity teacher only)      lam_pred only
#   fitnets     feature/hint KD (Romero 2015 FitNets): match the teacher embedding via a projector lam_latent only
#   crd         contrastive representation distillation (Tian 2020 CRD; InfoNCE)                  lam_contrast only
#   (ours = latcon: latent + contrastive, tuned in run_tuning.sh; final_best_s* there)
#
# Each with BOTH teachers (fidelity-aware ALIGNN and the old tier-blind one), seeds 42 43 44.
# 21 runs x ~10-15 min.  Finished runs are skipped.  Foreground, output visible.
#
# Usage (alignn_train active, from ~/material_discovery_gnn/scripts; step2 v5 and compare_runs.py here):
#     bash ../baselines/run_distill_baselines.sh
#     SEEDS="42" bash ../baselines/run_distill_baselines.sh        # quick, one seed
set -u
cd "${SCRIPTS:-$(pwd)}"
[ -f step2_align_crabnet_to_alignn.py ] || { echo "run this from the scripts/ folder"; exit 1; }
grep -q "missing_anchored" step2_align_crabnet_to_alignn.py || { echo "step2 is older than v5: replace it"; exit 1; }
python3 -c "import torch" 2>/dev/null || { echo "run 'conda activate alignn_train' first"; exit 1; }
BASE=${BASE:-~/material_discovery_gnn}
EXTRA=${EXTRA:-}
SEEDS=${SEEDS:-"42 43 44"}
NEW=${NEW_PACKS:-$BASE/models/alignment/teacher_embeddings_alignn_fidelity}
OLD=${OLD_PACKS:-$BASE/models/alignment/teacher_embeddings}
LOGS=$BASE/logs; mkdir -p "$LOGS"
INHIBIT=""; systemd-inhibit --what=idle --why=check true >/dev/null 2>&1 && INHIBIT="systemd-inhibit --what=sleep:idle:handle-lid-switch --why=step2"
SEL="--select_on guarded"

run () {   # run <name> <packs> <tag> <args...>
  local name=$1 packs=$2 tag=$3; shift 3
  [ -d "$packs" ] || { echo ">>> skip $name (teacher packs $packs not found)"; return; }
  if [ -f "$BASE/models/alignment/$name/results.json" ]; then echo ">>> skip $name (done)"; return; fi
  echo; echo "=================== $name   $(date '+%F %T')   $*"
  TEACHER_EMB_DIR="$packs" TEACHER_TAG="$tag" $INHIBIT \
    python3 -u step2_align_crabnet_to_alignn.py "$@" $SEL $EXTRA --run_name "$name" 2>&1 | tee "$LOGS/$name.log" \
    | grep --line-buffered -i -E "SELF-CHECK|^EPOCH|NEW BEST|EARLY|best epoch|^TEST TIER|traceback|error"
  [ -f "$BASE/models/alignment/$name/results.json" ] || { echo "!!! $name failed:"; tail -15 "$LOGS/$name.log"; exit 1; }
}

for s in $SEEDS; do
  for T in new old; do
    if [ $T = new ]; then P=$NEW; G=_alignnfid; else P=$OLD; G=""; fi
    run "kdb_kd_t1_${T}_s$s"   "$P" "$G" --ablation pred --lam_pred 0.3 --pred_mode tier1 --seed "$s"
    [ $T = new ] && run "kdb_kd_all_${T}_s$s" "$P" "$G" --ablation pred --lam_pred 0.3 --pred_mode all_heads --seed "$s"
    run "kdb_fitnets_${T}_s$s" "$P" "$G" --ablation full --lam_pred 0 --lam_latent 1 --lam_contrast 0 --seed "$s"
    run "kdb_crd_${T}_s$s"     "$P" "$G" --ablation full --lam_pred 0 --lam_latent 0 --lam_contrast 0.5 --seed "$s"
  done
done

echo; echo "#################### test, paired against the no-teacher control ####################"
for s in $SEEDS; do
  REF=final_ctrl_s$s
  [ -f "$BASE/models/alignment/$REF/test_predictions.csv" ] || { echo "($REF missing: run run_tuning.sh stage 4 first)"; continue; }
  L=""; for r in kdb_kd_t1_new kdb_kd_all_new kdb_fitnets_new kdb_crd_new final_best kdb_kd_t1_old kdb_fitnets_old kdb_crd_old; do
    [ -f "$BASE/models/alignment/${r}_s$s/test_predictions.csv" ] && L="$L ${r}_s$s"; done
  echo; echo "---- seed $s ----"
  python3 compare_runs.py --root "$BASE/models/alignment" "$REF" $L
done
echo "Done $(date '+%F %T')"
