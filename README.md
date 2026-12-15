# NeuroGraphDynamics

NeuroGraphDynamics is a framework for learning coarse-grained brain dynamics from dynamic
functional connectivity (dFC). A graph neural network embeds each connectivity state, and
a differential equation (neural ODE, SDE or CDE) learns how these states evolve. The
learned dynamics are used to classify cognitive states and to analyze how they differ.

The framework is applied to the Human Connectome Project Young Adult (HCP-YA) and Aging
(HCP-Aging) cohorts in three papers:

| Paper | Model | Status |
|---|---|---|
| 1. Ergodic breakdown of brain dynamics under chronnectome complexity across cognitive states and age | Graph neural ODE (Brain Dynamics Classifier, BDC) | bioRxiv 2026; code and instructions below |
| 2. Condition-specific graph neural SDEs | Graph neural SDE | Coming soon |
| 3. Neural controlled differential equations for cognitive state modulation | Shared network SDE + neural CDE | Coming soon |

## Repository structure

```
backbone/   models (model_graph_ode, model_network_sde, model_network_cde), GNN encoder,
            differential equation engines, losses
lib/        dFC computation (dfc_pipeline, fc_engine, task_regression), HCP dataset
            registry, data loading
scripts/    training, evaluation and job scripts
analysis/   analyses reported in the papers
config/     one config per model and cohort (config_p1_ya.yaml, config_p1_aging.yaml, ...)
data/       parquet split files and atlas (not included, see data/README.md)
test/       unit and end-to-end tests
```

## Installation

Python 3.12 with a CUDA build of PyTorch (CUDA 12.1 in `requirements.txt`). Versions used for the papers are pinned in
`requirements.txt`.

```bash
git clone https://github.com/<user>/NeuroGraphDynamics.git
cd NeuroGraphDynamics
conda create -n ngd python=3.12 && conda activate ngd
pip install -r requirements.txt
cp .env.example .env        # then set the paths in .env
```

`torch` and `torch_geometric` depend on your CUDA version. If the default build does not
match your GPU driver, install `torch` first from [pytorch.org](https://pytorch.org), then
`pip install -r requirements.txt`.

Every script reads its paths from `.env` (`NGD_PROJECT_DIR`, `NGD_DATA_DIR`,
`NGD_CKPT_DIR`, ...). Source it before running anything:

```bash
set -a; source .env; set +a
```

Check the installation with the tests (CPU, a few minutes):

```bash
python -m pytest test -q -k "not end_to_end"
```

## Data

The HCP data cannot be redistributed. [data/README.md](data/README.md) describes how to
download HCP-YA and HCP-Aging from ConnectomeDB, compute the dFC and build the parquet
split files the models read.

## Paper 1: Graph neural ODE (Brain Dynamics Classifier)

A GATv2 encoder embeds each dFC window. A neural ODE started from the first embedding
generates a latent trajectory. The classifier combines a time-averaged representation
with a trajectory representation, and ablating either at inference shows where
condition information resides.

| Experiment | Cohort | Atlas | Config | Data |
|---|---|---|---|---|
| A | HCP-YA | cortical (100 regions) | `config/config_p1_ya.yaml` | `ya_*_set_v1.parquet` |
| B | HCP-YA | cortico-subcortical (116 regions) | `config_p1_ya.yaml` with `n_rois: 116` | `ya_*_set_v2.parquet` |
| C | HCP-Aging | cortical | `config/config_p1_aging.yaml` | `aging_*_set_v1.parquet` |
| D | HCP-Aging | cortico-subcortical | `config_p1_aging.yaml` with `n_rois: 116` | `aging_*_set_v2.parquet` |

The configs match the trained models of Experiments A and C. For B and D, change
`n_rois` and the tag as noted in the config comments. The alignment-loss ablation is
`config/p1_ablations/abl_align.yaml`.

### Train

On one machine with several GPUs (distributed data parallel, 8 GPUs in the paper):

```bash
CONFIG_FILE=config/config_p1_ya.yaml \
DATASET_FILES="$NGD_DATA_DIR/ya_train_set_v1.parquet" \
NUM_GPUS=8 bash scripts/run_train_local.sh
```

or directly:

```bash
torchrun --nproc_per_node=8 scripts/train.py -c config/config_p1_ya.yaml \
    -t $NGD_DATA_DIR/ya_train_set_v1.parquet
```

Checkpoints go to `$NGD_CKPT_DIR/<tag>/`.

### Evaluate

Test metrics (accuracy with bootstrap CI, F1, AUC, κ, MCC), confusion matrices and the
component ablation (full model, trajectory only, time-averaged only):

```bash
python scripts/evaluate.py --ckpt $NGD_CKPT_DIR/<tag>/<best>.pth \
    --dataset $NGD_DATA_DIR/ya_test_set_v1.parquet --output experiments/results/<tag>
```

### Analyses

First save the latent embeddings and trajectories of the test set, then run the
analyses on them:

```bash
python analysis/extract_trajectories.py --ckpt <ckpt> --dataset <test parquet> --output <dir>
```

| Analysis | Script | Paper |
|---|---|---|
| Ergodicity gap, temporal variance ratio | `analysis/ergodicity_test.py` | Results, Fig. 3 |
| Label permutation of trajectory-only accuracy | `analysis/null_model.py` | Suppl. A3 |
| Participation ratio (dynamical richness) | `analysis/dimensionality.py` | Fig. 3c |
| Path length vs connectivity amplitude (energy proxy) | `analysis/energy_proxy.py` | Fig. 5c |
| Path length vs trajectory-only confidence | `analysis/sample_level_gradient.py` | Fig. 2d |
| Fluid intelligence: prediction and median split | `analysis/behavioral_prediction.py`, `analysis/group_trajectory_analysis.py` | Suppl. A6 |
| Aging within HCP-Aging, cross-cohort richness | `analysis/lifespan_rest.py` | Fig. 4, Suppl. A9 |
| Task timing: random start, inter-subject correlation | `analysis/timing_shift_test.py`, `analysis/isc_dfc.py` | Suppl. A11 |
| Time-averaged dFC classifier, with and without task regression | `analysis/time_averaged_dfc_baseline.py` | Suppl. A11 |

Each script's header gives its exact command and inputs.

## Citation

If you use this code, please cite:

```bibtex
@article{kazemivash2026ergodic,
  title     = {Ergodic breakdown of brain dynamics under chronnectome complexity across cognitive states and age},
  author    = {Kazemivash, Behnam and Zhu, David},
  journal   = {bioRxiv},
  pages     = {2026--11},
  year      = {2026},
  publisher = {Cold Spring Harbor Laboratory}
}
```

## License

MIT, see [LICENSE](LICENSE).
