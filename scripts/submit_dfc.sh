#!/usr/bin/env bash
# =============================================================================
# submit_dfc.sh — submit one run_dfc_pipeline.sh array job per condition
# =============================================================================
# Run from the project root. Settings are passed to run_dfc_pipeline.sh
# defaults give unregressed cortical dFC for every HCP-YA condition.
#
#
# Author: Behnam Kazemivash
# =============================================================================
set -euo pipefail
set -a; source .env; set +a

DATASET="${DATASET:-ya}"
HCP_ROOT="${HCP_ROOT:-$NGD_HCP_YA_ROOT/task-fMRI}"
OUTPUT_DIR="${OUTPUT_DIR:-$NGD_DFC_DIR/HCP-YA}"
LOG_DIR="${LOG_DIR:-$NGD_DFC_DIR/log}"
ATLAS="${ATLAS:-cortical}"
ATLAS_IMG="${ATLAS_IMG:-${NGD_ATLAS_IMG:-}}"
TASK_REGRESSION="${TASK_REGRESSION:-none}"
GRADIENT="${GRADIENT:-0}"
CONDITIONS="${CONDITIONS:-rfMRI_REST1_LR tfMRI_EMOTION_LR tfMRI_GAMBLING_LR tfMRI_LANGUAGE_LR tfMRI_MOTOR_LR tfMRI_RELATIONAL_LR tfMRI_SOCIAL_LR tfMRI_WM_LR}"
TEST="${TEST:-0}"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
N=$(find "$HCP_ROOT" -mindepth 1 -maxdepth 1 -type d | wc -l)
[[ "$TEST" == 1 ]] && N=3
echo "Subjects: $N | atlas: $ATLAS | regression: $TASK_REGRESSION | output: $OUTPUT_DIR"

for c in $CONDITIONS; do
    sbatch --export=ALL,DATASET="$DATASET",CONDITION="$c",HCP_ROOT="$HCP_ROOT",OUTPUT_DIR="$OUTPUT_DIR",ATLAS="$ATLAS",ATLAS_IMG="$ATLAS_IMG",TASK_REGRESSION="$TASK_REGRESSION",GRADIENT="$GRADIENT" \
           --array=0-$((N-1)) -J "dFC_${c}_${ATLAS}_${TASK_REGRESSION}" \
           -o "$LOG_DIR/%x_%A_%a.out" scripts/run_dfc_pipeline.sh
done
