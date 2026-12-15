#!/usr/bin/env bash
# =============================================================================
# run_dfc_pipeline.sh — SLURM array job: dFC for one condition
# =============================================================================
# Computes sliding-window dFC (Pearson, window 30 TRs, stride 1) with
# lib/dfc_pipeline.py. Usually submitted by scripts/submit_dfc.sh, which sets
# every variable below; it can also be submitted directly:
#
#   sbatch --export=ALL,CONDITION=tfMRI_WM_LR --array=0-<N-1> \
#          -o <log dir>/%x_%A_%a.out scripts/run_dfc_pipeline.sh
#
# Author: Behnam Kazemivash
# =============================================================================
#SBATCH --job-name=dFC
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=out_%x_%A_%a.log
##SBATCH --partition=<partition>        # set for your cluster

# --- Paths from .env (submit from the project root)
ENV_FILE="${NGD_ENV_FILE:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/.env}"
[[ -f "$ENV_FILE" ]] || { echo "Error: $ENV_FILE not found (cp .env.example .env)"; exit 1; }
set -a; source "$ENV_FILE"; set +a

# --- Settings
DATASET="${DATASET:-ya}"
CONDITION="${CONDITION:?set CONDITION, e.g. tfMRI_WM_LR}"
HCP_ROOT="${HCP_ROOT:-$NGD_HCP_YA_ROOT/task-fMRI}"
OUTPUT_DIR="${OUTPUT_DIR:-$NGD_DFC_DIR/HCP-YA}"
ATLAS="${ATLAS:-cortical}"
ATLAS_IMG="${ATLAS_IMG:-${NGD_ATLAS_IMG:-}}"
TASK_REGRESSION="${TASK_REGRESSION:-none}"
EV_DIR="${EV_DIR:-}"
GRADIENT="${GRADIENT:-0}"

[[ -f "${NGD_SETUP_SCRIPT:-}" ]] && source "$NGD_SETUP_SCRIPT"

if [[ "${CONDITION^^}" == *REST* && "$TASK_REGRESSION" != none ]]; then
    echo "Skip: $CONDITION is resting state; reuse the unregressed files."; exit 0
fi
[[ "$ATLAS" == cortico-subcortical && ! -f "$ATLAS_IMG" ]] && {
    echo "Error: ATLAS=cortico-subcortical needs ATLAS_IMG (got '$ATLAS_IMG')"; exit 1; }
[[ -d "$HCP_ROOT" ]] || { echo "Error: HCP_ROOT not found: $HCP_ROOT"; exit 1; }
mkdir -p "$OUTPUT_DIR"
cd "$NGD_PROJECT_DIR" || exit 1

mapfile -t SUBJECTS < <(find "$HCP_ROOT" -mindepth 1 -maxdepth 1 -type d | sort | xargs -I{} basename {})
SUBJECT="${SUBJECTS[$SLURM_ARRAY_TASK_ID]:-}"
[[ -n "$SUBJECT" ]] || { echo "Error: no subject for array index $SLURM_ARRAY_TASK_ID"; exit 1; }

python -u lib/dfc_pipeline.py \
    --root "$HCP_ROOT" --subject "$SUBJECT" --dataset "$DATASET" --condition "$CONDITION" \
    --mode dynamic --metric PC --window 30 --stride 1 --n-rois 100 \
    --atlas "$ATLAS" ${ATLAS_IMG:+--atlas-img "$ATLAS_IMG"} \
    --output "$OUTPUT_DIR" --task-regression "$TASK_REGRESSION" \
    ${EV_DIR:+--ev-dir "$EV_DIR"} \
    $([[ "$GRADIENT" == 1 ]] && echo --gradient)
