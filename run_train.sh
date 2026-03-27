#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# SLURM Job Script — Brain Dynamics Classifier
# ─────────────────────────────────────────────────────────────────────────────
# Usage:
#   sbatch run_train.sh
#
# To switch between ODE (Scenario 1) and SDE (Scenario 2), edit config.yaml:
#   MODEL:
#     engine: ode   ← Scenario 1
#     engine: sde   ← Scenario 2
#
# Author: Behnam Kazemivash
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -p gpu
#SBATCH -J BrainDynamics
#SBATCH -t 120:00:00
#SBATCH --gres=gpu:a100v2:8
#SBATCH --mem=64g
#SBATCH --oversubscribe
#SBATCH -o /gs/gsfs0/users/bkazemivas/Projects/NeuroGraphDynamics/experiments/log/slurm_%x_%j.out

# --- Project paths ------------------------------------------------------------
PROJECT_DIR="/gs/gsfs0/users/bkazemivas/Projects/NeuroGraphDynamics"
CONFIG_FILE="$PROJECT_DIR/config/config_gnn_ode.yaml"
DATASET_FILE="$PROJECT_DIR/data/ya_train_set.parquet"
SAVE_DIR="$PROJECT_DIR/experiments/checkpoints"
LOG_DIR="$PROJECT_DIR/experiments/log"

NUM_GPUS=8
NODE=$(hostname)

if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "Error: config file not found: $CONFIG_FILE"
    exit 1
fi
if [[ ! -f "$DATASET_FILE" ]]; then
    echo "Error: dataset file not found: $DATASET_FILE"
    exit 1
fi

# --- Environment --------------------------------------------------------------
source /gs/gsfs0/users/bkazemivas/setup.sh
eval "$(conda shell.bash hook)"
conda activate pyg-env

export OMP_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# --- GPU check ----------------------------------------------------------------
if ! command -v nvidia-smi &> /dev/null; then
    echo "Error: nvidia-smi not found — CUDA may not be available."
    exit 1
fi

# --- Auto-detect free GPUs ----------------------------------------------------
# Ranks all GPUs by memory usage (ascending) and picks the NUM_GPUS
# least-used ones. Works regardless of which GPUs are already occupied
# by other jobs on the node.
get_free_gpus() {
    local n=$1
    nvidia-smi \
        --query-gpu=index,memory.used \
        --format=csv,noheader,nounits \
        | sort -t',' -k2 -n \
        | head -n "$n" \
        | awk -F',' '{print $1}' \
        | paste -sd','
}

CUDA_VISIBLE_DEVICES=$(get_free_gpus "$NUM_GPUS")

if [[ -z "$CUDA_VISIBLE_DEVICES" ]]; then
    echo "Error: could not detect $NUM_GPUS free GPUs."
    exit 1
fi

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES

echo ""

# --- Launch -------------------------------------------------------------------
cd "$PROJECT_DIR" || exit 1

if [[ "$NUM_GPUS" -eq 1 ]]; then
    python train.py \
        -c "$CONFIG_FILE" \
        -t "$DATASET_FILE" \
        -s "$SAVE_DIR" \
        -l "$LOG_DIR"
else
    torchrun \
        --nproc_per_node="$NUM_GPUS" \
        --nnodes=1 \
        --node_rank=0 \
        --master_addr="localhost" \
        --master_port=29500 \
        train.py \
            -c "$CONFIG_FILE" \
            -t "$DATASET_FILE" \
            -s "$SAVE_DIR" \
            -l "$LOG_DIR"
fi

EXIT_CODE=$?

echo ""
echo "========================================"
echo "  End time : $(date)"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo "  Status   : COMPLETED ✓"
else
    echo "  Status   : FAILED (exit code $EXIT_CODE)"
fi
echo "========================================"

exit $EXIT_CODE