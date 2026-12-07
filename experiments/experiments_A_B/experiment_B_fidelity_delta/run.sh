#!/usr/bin/env bash
# Experiment B: fidelity-corrected teacher vs student, tier by tier.
# Usage:  bash run.sh            (uses ~/material_discovery_gnn/scripts and run full_t1pred_s42)
#         RUN=label_s42 bash run.sh      SAVE_PACKS=1 bash run.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="${SCRIPTS_DIR:-$HOME/material_discovery_gnn/scripts}"
RUN="${RUN:-full_t1pred_s42}"
EXTRA=""; [ "${SAVE_PACKS:-0}" = "1" ] && EXTRA="--save_packs"
mkdir -p "$SCRIPTS_DIR/../logs"
cd "$SCRIPTS_DIR"
python3 "$HERE/fidelity_delta_check.py" --scripts_dir "$SCRIPTS_DIR" --run "$RUN" $EXTRA \
    2>&1 | tee "$SCRIPTS_DIR/../logs/experiment_B_fidelity_delta_${RUN}.log"
