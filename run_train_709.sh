#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# run_train_709.sh — Brain Dynamics Classifier
# Target : dedicated local machine with 8 x NVIDIA A40
# Usage  : bash run_train_709.sh
# Author : Behnam Kazemivash
# ─────────────────────────────────────────────────────────────────────────────

set -eo pipefail

# --- Config -----------------------------------------------
PROJECT_DIR="/gs/gsfs0/users/bkazemivas/Projects/NeuroGraphDynamics"
CONFIG_FILE="$PROJECT_DIR/config/config_gnn_de.yaml"
DATASET_FILE="$PROJECT_DIR/data/aging_train_set.parquet"
SAVE_DIR="$PROJECT_DIR/experiments/checkpoints"
LOG_DIR="$PROJECT_DIR/experiments/log"
NUM_GPUS=8
MASTER_PORT="${MASTER_PORT:-29500}"

# --- Sanity checks ----------------------------------------
[[ -f "$CONFIG_FILE"  ]] || { echo "Error: config not found: $CONFIG_FILE";  exit 1; }
[[ -f "$DATASET_FILE" ]] || { echo "Error: dataset not found: $DATASET_FILE"; exit 1; }

# --- Experiment tag + log file (mirrors SLURM -o) ---------
EXPERIMENT_TAG=$(grep 'tag:' "$CONFIG_FILE" | awk '{print $2}')
LOG_FILE="$LOG_DIR/${EXPERIMENT_TAG}_$(date +%Y%m%d_%H%M%S).log"

# --- Environment ------------------------------------------
set +u
eval "$(conda shell.bash hook)"
conda activate pyg-env
set -u

export OMP_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONUNBUFFERED=1
export TORCH_ALLOW_TF32=1
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$PROJECT_DIR"
echo ""

torchrun \
    --nproc_per_node="$NUM_GPUS" \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="localhost" \
    --master_port="$MASTER_PORT" \
    train.py \
        -c "$CONFIG_FILE" \
        -t "$DATASET_FILE" \
        -s "$SAVE_DIR" \
        -l "$LOG_DIR" \
    2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
echo "========================================"
echo "  End time : $(date)"
[[ $EXIT_CODE -eq 0 ]] && echo "  Status   : COMPLETED ✓" \
                        || echo "  Status   : FAILED (exit code $EXIT_CODE)"
echo "========================================"
exit $EXIT_CODE