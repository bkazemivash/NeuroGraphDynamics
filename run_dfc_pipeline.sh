#!/usr/bin/env bash
# =============================================================================
# run_dfc.sh — SLURM dFC Pipeline Script
# =============================================================================
# Computes dynamic functional connectivity matrices for HCP subjects
# using dfc_pipeline.py. Supports cortical-only and cortical+subcortical
# atlas modes.
#
# Usage:
#   Edit the configuration block below, then:
#       sbatch run_dfc.sh
#
# Configuration variables:
#   DATASET    : 'ya' for HCP Young Adults | 'aging' for HCP Aging
#   CONDITION  : HCP condition string — run:
#                    python lib/dfc_pipeline.py --list-conditions --dataset <DATASET>
#                to see valid options
#   HCP_ROOT   : Root directory containing subject folders
#   OUTPUT_DIR : Directory where dFC .npy files will be saved
#   ATLAS      : 'cortical' — Schaefer 100 only (default)
#                'merged'   — Schaefer 100 + Melbourne Scale I (116 ROIs)
#   ATLAS_IMG  : Path to pre-merged NIfTI. Required when ATLAS=merged,
#                ignored when ATLAS=cortical.
#                File: Schaefer2018_100Parcels_7Networks_order_
#                      Tian_Subcortex_S1_MNI152NLin6Asym_2mm.nii.gz
#                Download: https://github.com/yetianmed/subcortex
#                    Group-Parcellation/3T/Cortex-Subcortex/MNIvolumetric/
#
# Array range:
#   Update --array to match your subject count:
#       HCP-YA    : --array=0-1066  (~1067 subjects)
#       HCP-Aging : --array=0-699   (~700  subjects)
#
# Author: Behnam Kazemivash
# =============================================================================
#SBATCH --job-name=HCP_dFC_PC_WM
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=ht
#SBATCH --time=04:00:00
#SBATCH --mem=128G
#SBATCH --array=0-1066
#SBATCH --output=/gs/gsfs0/users/david_zhu_lab/OpenSourceDatasets/Behnam/HCPv2/log/out_%x_%A_%a.log

# --- Edit configuration before submitting ------------------------------------
DATASET="ya"
CONDITION="tfMRI_WM_LR"
HCP_ROOT="/gs/gsfs0/users/david_zhu_lab/OpenSourceDatasets/HCP-YA/task-fMRI"
OUTPUT_DIR="/gs/gsfs0/users/david_zhu_lab/OpenSourceDatasets/Behnam/HCPv2/HCP-YA"

# --- ATLAS="cortical"
# --- ATLAS_IMG=""
ATLAS="merged"
ATLAS_IMG="/gs/gsfs0/users/bkazemivas/Projects/NeuroGraphDynamics/data/Schaefer2018_100Parcels_7Networks_order_Tian_Subcortex_S1_MNI152NLin6Asym_2mm.nii.gz"
# -----------------------------------------------------------------------------

source ~/setup.sh

[[ -d "$HCP_ROOT"   ]] || { echo "Error: HCP_ROOT not found: $HCP_ROOT"; exit 1; }
[[ -d "$OUTPUT_DIR" ]] || mkdir -p "$OUTPUT_DIR"

mapfile -t SUBJECTS < <(
    find "$HCP_ROOT" -mindepth 1 -maxdepth 1 -type d | sort | xargs -I{} basename {}
)
SUBJECT="${SUBJECTS[$SLURM_ARRAY_TASK_ID]}"
[[ -z "$SUBJECT" ]] && { echo "Error: no subject for array index $SLURM_ARRAY_TASK_ID"; exit 1; }

echo ""

python -u lib/dfc_pipeline.py  \
    --root       "$HCP_ROOT"   \
    --subject    "$SUBJECT"    \
    --dataset    "$DATASET"    \
    --condition  "$CONDITION"  \
    --mode       dynamic       \
    --metric     PC            \
    --window     30            \
    --stride     1             \
    --n-rois     100           \
    --atlas      "$ATLAS"      \
    --atlas-img  "$ATLAS_IMG"  \
    --output     "$OUTPUT_DIR" \
    --gradient