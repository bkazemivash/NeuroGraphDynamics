#!/bin/bash
# =============================================================================
# run_train_local.sh — Brain Dynamics Classifier
# Target : dedicated local machine with 8 x NVIDIA A40
# Author : Behnam Kazemivash
# =============================================================================

set -eo pipefail


ENV_FILE="${NGD_ENV_FILE:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/.env}"
[[ -f "$ENV_FILE" ]] || { echo "Error: $ENV_FILE not found (cp .env.example .env)"; exit 1; }
set -a; source "$ENV_FILE"; set +a

# --- Config -----------------------------------------------
PROJECT_DIR="$NGD_PROJECT_DIR"
CONFIG_FILE="${CONFIG_FILE:-$PROJECT_DIR/config/config_p1_ya.yaml}"
DATASET_FILES="${DATASET_FILES:-$NGD_DATA_DIR/ya_train_set_v1.parquet}"   # space-separated
SAVE_DIR="$NGD_CKPT_DIR"
LOG_DIR="$NGD_LOG_DIR"
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29500}"

# --- Sanity checks ----------------------------------------
[[ -f "$CONFIG_FILE"  ]] || { echo "Error: config not found: $CONFIG_FILE";  exit 1; }
read -ra DATASETS <<< "$DATASET_FILES"
for f in "${DATASETS[@]}"; do
    [[ -f "$f" ]] || { echo "Error: dataset not found: $f"; exit 1; }
done


EXPERIMENT_TAG=$(grep 'tag:' "$CONFIG_FILE" | awk '{print $2}')
LOG_FILE="$LOG_DIR/${EXPERIMENT_TAG}_$(date +%Y%m%d_%H%M%S).log"

# --- Environment ------------------------------------------
set +u
eval "$(conda shell.bash hook)"
conda activate "$NGD_CONDA_ENV"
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
    scripts/train.py \
        -c "$CONFIG_FILE" \
        -t "${DATASETS[@]}" \
        -s "$SAVE_DIR" \
        -l "$LOG_DIR" \
    2>&1 | tee "$LOG_FILE"

EXIT_CODE=${PIPESTATUS[0]}

echo ""
echo "========================================"
echo "  End time : $(date)"
[[ $EXIT_CODE -eq 0 ]] && echo "  Status   : COMPLETED" \
                        || echo "  Status   : FAILED (exit code $EXIT_CODE)"
echo "========================================"
exit $EXIT_CODE