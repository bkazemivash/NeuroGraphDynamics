#!/bin/bash
# =============================================================================
# run_eval_p2.sh — SLURM job: full project 2 analysis chain for one checkpoint
# =============================================================================
#SBATCH -J P2_eval
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -p gpu
#SBATCH --gres=gpu:a100v2:1
#SBATCH -t 12:00:00
#SBATCH --mem=64g
#SBATCH -o experiments/log/slurm_%x_%j.out

set -eo pipefail
ENV_FILE="${NGD_ENV_FILE:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}/.env}"
[[ -f "$ENV_FILE" ]] || { echo "Error: $ENV_FILE not found"; exit 1; }
set -a; source "$ENV_FILE"; set +a
if [[ -f "${NGD_SETUP_SCRIPT:-}" ]]; then source "$NGD_SETUP_SCRIPT"; fi
CONDA_ENV="${CONDA_ENV:-${NGD_CONDA_ENV:-pyg-env}}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
set -u

cd "${SLURM_SUBMIT_DIR:-$NGD_PROJECT_DIR}"
if [[ -z "${CKPT:-}" ]]; then
    TAG="${TAG:?set TAG or CKPT via --export}"
    CKPT=$(ls -t "$NGD_CKPT_DIR/$TAG"/*.pth 2>/dev/null | head -1)
fi
[[ -f "$CKPT" ]] || { echo "Error: checkpoint not found: ${CKPT:-<none>}"; exit 1; }
TAG="${TAG:-$(basename "$(dirname "$CKPT")")}"
STEPS="${STEPS:-eval joint drift sigma vf sim}"
N_SHUFFLE="${N_SHUFFLE:-2}"
DATA="${DATA:-data/ya_test_set_v2.parquet data/aging_test_set_v2.parquet}"
L="experiments/log/eval_${TAG}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
echo "Node $(hostname) | GPU ${CUDA_VISIBLE_DEVICES:-?} | $CKPT | steps: $STEPS"

run() { echo "[$(date +%H:%M)] $1"; shift; "$@"; }
for s in $STEPS; do
  case $s in
    eval)  run eval  python scripts/evaluate_network_dyn.py --ckpt "$CKPT" --data $DATA \
                       --n-shuffle "$N_SHUFFLE" > "${L}_eval.log" 2>&1 ;;
    joint) run joint python scripts/joint_metrics.py \
                       --pred "experiments/results/$TAG/predictions.npz" > "${L}_joint.log" 2>&1 ;;
    drift|sigma)
           run "$s"  python scripts/evaluate_network_dyn.py --ckpt "$CKPT" --data $DATA \
                       --ablate "$s" --n-shuffle 0 --no-figures > "${L}_ablate-$s.log" 2>&1 ;;
    vf)    run vf    python analysis/vector_field.py --ckpt "$CKPT" --data $DATA \
                       --no-figures > "${L}_vf.log" 2>&1 ;;
    sim)   run sim   python analysis/simulate_sde.py --ckpt "$CKPT" --data $DATA \
                       > "${L}_sim.log" 2>&1 ;;
    *)     echo "Unknown step: $s"; exit 1 ;;
  esac
done
echo "[$(date +%H:%M)] done | logs: ${L}_*.log"
