#!/usr/bin/env bash
# Tuning of the distillation (step 2 v5) with the fidelity-aware teacher, chosen on VALIDATION only,
# then a 3-seed final comparison on test. Runs in the foreground; finished runs are skipped on rerun.
#
#   Stage 1  latcon grid (seed 42):     lam_latent {0.5, 1, 2} x lam_contrast {0.25, 0.5, 1}        9 runs
#   Stage 2  drift guard on the best:    lam_anchor {0.05, 0.2}                                      2 runs
#   Stage 3  corrected L_pred on best:   pred_mode {missing_anchored, missing_raw} x cap {0.25,0.5,1} 6 runs
#   Stage 4  final, seeds 42 43 44:      control (no teacher) + best configuration                  6 runs
# All runs use checkpoint selection "guarded" (mean of the 3 tiers + penalty if compositions without a
# structure get worse). The configuration is picked with summarize_tuning.py on validation; test is only
# read in stage 4 by compare_runs.py.  ~10-15 min per run on your GPU -> ~5-6 h in total.
#
# Usage (alignn_train active, from ~/material_discovery_gnn/scripts):
#     bash run_tuning.sh            # everything
#     STAGES="1 2" bash run_tuning.sh   # only some stages
set -u
cd "$(dirname "$0")"
BASE=${BASE:-~/material_discovery_gnn}
EXTRA=${EXTRA:-}            # extra step-2 options for every run (e.g. EXTRA="--epochs 40")
SUM="python3 summarize_tuning.py --root $BASE/models/alignment"
export TEACHER_EMB_DIR=${TEACHER_EMB_DIR:-$BASE/models/alignment/teacher_embeddings_alignn_fidelity}
export TEACHER_TAG=${TEACHER_TAG:-_alignnfid}
LOGS=$BASE/logs; mkdir -p "$LOGS"
INHIBIT=""; systemd-inhibit --what=idle --why=check true >/dev/null 2>&1 && INHIBIT="systemd-inhibit --what=sleep:idle:handle-lid-switch --why=step2"
STAGES=${STAGES:-"1 2 3 4"}
COMMON="--ablation full --select_on guarded"

python3 -c "import torch" 2>/dev/null || { echo "run 'conda activate alignn_train' first"; exit 1; }
grep -q "missing_anchored" step2_align_crabnet_to_alignn.py || { echo "step2_align_crabnet_to_alignn.py is older than v5: replace it"; exit 1; }
if pgrep -f step2_align_crabnet_to_alignn.py > /dev/null; then echo "a step-2 run is already running:"; pgrep -af step2_align; exit 1; fi

run () {   # run <name> <args...>
  local name=$1; shift
  if [ -f "$BASE/models/alignment/$name/results.json" ]; then echo ">>> skip $name (done)"; return; fi
  echo; echo "=================== $name   $(date '+%F %T')   $*"
  $INHIBIT \
    python3 -u step2_align_crabnet_to_alignn.py "$@" $EXTRA --run_name "$name" 2>&1 | tee "$LOGS/$name.log" \
    | grep --line-buffered -i -E "SOFT LABELS|   Tier [123]|SELF-CHECK|^EPOCH|NEW BEST|EARLY|best epoch|^TEST TIER|traceback|error"
  [ -f "$BASE/models/alignment/$name/results.json" ] || { echo "!!! $name failed:"; tail -15 "$LOGS/$name.log"; exit 1; }
}

if [[ " $STAGES " == *" 1 "* ]]; then
  echo "########## STAGE 1: latcon grid (validation) ##########"
  for L in 0.5 1 2; do for C in 0.25 0.5 1; do
    run "tune_lc_L${L}_C${C}_s42" $COMMON --lam_pred 0 --lam_latent "$L" --lam_contrast "$C" --seed 42
  done; done
  $SUM --prefix tune_lc_
fi
BEST1=$($SUM --prefix tune_lc_ --best_args 2>/dev/null) || BEST1="--lam_pred 0 --lam_latent 1 --lam_contrast 0.5"

if [[ " $STAGES " == *" 2 "* ]]; then
  echo "########## STAGE 2: drift guard on the best latcon ($BEST1) ##########"
  for A in 0.05 0.2; do run "tune_anc_A${A}_s42" $COMMON $BEST1 --lam_anchor "$A" --seed 42; done
  $SUM --prefix tune_lc_ tune_anc_
fi
BEST2=$($SUM --prefix tune_lc_ tune_anc_ --best_args 2>/dev/null) || BEST2="$BEST1"
BEST2_NOPRED=$(echo "$BEST2" | sed 's/--lam_pred [0-9.]*//')

if [[ " $STAGES " == *" 3 "* ]]; then
  echo "########## STAGE 3: corrected L_pred on top of ($BEST2_NOPRED) ##########"
  for M in missing_anchored missing_raw; do for CAP in 0.25 0.5 1; do
    run "tune_pred_${M#missing_}_cap${CAP}_s42" $COMMON $BEST2_NOPRED --lam_pred 1 --pred_mode "$M" --pred_cap "$CAP" --seed 42
  done; done
  $SUM --prefix tune_lc_ tune_anc_ tune_pred_
fi
BEST=$($SUM --prefix tune_lc_ tune_anc_ tune_pred_ --best_args 2>/dev/null) || BEST="$BEST2"

if [[ " $STAGES " == *" 4 "* ]]; then
  echo "########## STAGE 4: final 3 seeds  -- best (on validation): $BEST ##########"
  echo "$BEST" > "$BASE/models/alignment/FINAL_CONFIG.txt"
  for s in 42 43 44; do
    run "final_ctrl_s$s" --ablation label --select_on guarded --seed "$s"
    run "final_best_s$s" $COMMON $BEST --seed "$s"
  done
  echo; echo "#################### FINAL (test, paired bootstrap; first time test is read) ####################"
  for s in 42 43 44; do echo; echo "---- seed $s ----"; python3 compare_runs.py --root "$BASE/models/alignment" "final_ctrl_s$s" "final_best_s$s"; done
fi
echo; echo "Done $(date '+%F %T')"
