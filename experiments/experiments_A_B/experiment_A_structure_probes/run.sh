#!/usr/bin/env bash
# Experiment A: structure probes + fair retrieval control.
# Usage:  bash run.sh            (uses ~/material_discovery_gnn/scripts)
#         SCRIPTS_DIR=/path/to/scripts RUNS="label_s42 full_t1pred_s42" bash run.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="${SCRIPTS_DIR:-$HOME/material_discovery_gnn/scripts}"
RUNS="${RUNS:-label_s42 pred_latent_t1pred_s42 full_t1pred_s42}"
WORKERS="${WORKERS:-8}"
mkdir -p "$SCRIPTS_DIR/../logs"
cd "$SCRIPTS_DIR"
python3 "$HERE/probe_structure.py" --scripts_dir "$SCRIPTS_DIR" --runs $RUNS --workers "$WORKERS" \
    2>&1 | tee "$SCRIPTS_DIR/../logs/experiment_A_structure_probes.log"
