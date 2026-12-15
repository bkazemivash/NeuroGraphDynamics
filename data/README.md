# Data

The framework uses two Human Connectome Project datasets. Neither can be redistributed,
so this folder contains no imaging data. Download both from the original sources, compute
the dFC with the scripts below, and list the dFC files in parquet split files here.

## 1. Download the HCP data

| Dataset | Source | What to download |
|---|---|---|
| HCP Young Adult (HCP-YA) | [ConnectomeDB](https://balsa.wustl.edu) (HCP-YA release) | Resting-state and task fMRI, minimally preprocessed and ICA-FIX denoised, volumetric MNI space; task EV files (for optional task regression); behavioral data (fluid cognition) |
| HCP Aging (HCP-A) | [ConnectomeDB](https://balsa.wustl.edu), Aging Adult Brain Connectome (AABC) Release 1, baseline visits (V1) | Resting-state and task fMRI (CARIT, FACENAME, VISMOTOR), minimally preprocessed and ICA-FIX denoised, volumetric MNI space; demographic and cognition data (fluid intelligence) |

Both are distributed through ConnectomeDB on BALSA and require registration and acceptance of each dataset's data use terms. Keep the HCP folder layout
(`<subject>/MNINonLinear/Results/<condition>/`), which `lib/dfc_pipeline.py` expects.

For the cortico-subcortical atlas (116 regions), download
`Schaefer2018_100Parcels_7Networks_order_Tian_Subcortex_S1_MNI152NLin6Asym_2mm.nii.gz`
from [github.com/yetianmed/subcortex](https://github.com/yetianmed/subcortex)
(`Group-Parcellation/3T/Cortex-Subcortex/MNIvolumetric/`) into this folder. The cortical
atlas (Schaefer 100) is fetched automatically by nilearn.

## 2. Set the paths

Copy `.env.example` to `.env` in the project root and set at least:

```bash
NGD_HCP_YA_ROOT=/path/to/HCP-YA          # subject folders
NGD_HCP_AGING_ROOT=/path/to/HCP-Aging
NGD_DFC_DIR=/path/to/dFC                 # output of step 3
NGD_DATA_DIR=${NGD_PROJECT_DIR}/data     # parquet files and atlas (this folder)
NGD_ATLAS_IMG=${NGD_DATA_DIR}/Schaefer2018_100Parcels_7Networks_order_Tian_Subcortex_S1_MNI152NLin6Asym_2mm.nii.gz
```

## 3. Compute the dFC

Sliding-window Pearson correlation of the regional time series (window 30 TRs, stride 1).
One `.npy` file per subject and run, of shape (windows, regions, regions).

```bash
# On SLURM: one array job per condition, one subject per task
bash scripts/submit_dfc.sh                                    # HCP-YA, cortical (100 regions)
ATLAS=cortico-subcortical bash scripts/submit_dfc.sh          # HCP-YA, 116 regions
DATASET=aging HCP_ROOT=$NGD_HCP_AGING_ROOT OUTPUT_DIR=$NGD_DFC_DIR/HCP-Aging \
    CONDITIONS="<conditions>" bash scripts/submit_dfc.sh      # HCP-Aging

# One subject and condition, without SLURM
python lib/dfc_pipeline.py --root $NGD_HCP_YA_ROOT --subject 100307 \
    --dataset ya --condition tfMRI_WM_LR --mode dynamic --window 30 --stride 1 \
    --atlas cortico-subcortical --atlas-img $NGD_ATLAS_IMG -o $NGD_DFC_DIR/HCP-YA

# List the valid conditions of a dataset
python lib/dfc_pipeline.py --list-conditions --dataset aging
```

Task regression (Paper 1 supplement) adds `TASK_REGRESSION=canonical`; the outputs get
the suffix `_taskreg-canonical`. Check a regressed set against the original with
`scripts/check_dfc.py`.

## 4. Build the parquet split files

Each split is a parquet file with one row per dFC file, one run per condition and subject:

| Column | Content |
|---|---|
| `File_Path` | absolute path to the dFC `.npy` file |
| `Subject_ID` | HCP-YA: integer ID (e.g. `100206`); HCP-Aging: ID with visit (e.g. `HCA6000030_V1`) |
| `Age` | age in years (integer) |
| `Gender` | `M` or `F` |
| `Race`, `Ethnicity` | as in the demographic data |
| `State` | condition index (below) |

| Index | HCP-YA | HCP-Aging |
|---|---|---|
| 0 | REST | REST |
| 1 | EMOTION | CARIT |
| 2 | GAMBLING | FACENAME |
| 3 | LANGUAGE | VISMOTOR |
| 4 | MOTOR | |
| 5 | RELATIONAL | |
| 6 | SOCIAL | |
| 7 | WM | |

dFC files are named by `lib/dfc_pipeline.py` as
`<subject>_<condition>_run<i>_PC_dynamic[_taskreg-<method>].npy`, e.g.
`100206_emotion_run1_PC_dynamic.npy` or `HCA6000030_V1_MR_carit_run1_PC_dynamic.npy`.
The cohort is detected from the number of conditions in the file. Train and test sets are
split by subject, and every subject contributes one run of each condition.

| File | Content | Subjects (train / test) |
|---|---|---|
| `ya_{train,test}_set_v1.parquet`, `aging_{train,test}_set_v1.parquet` | cortical atlas, 100 regions (Paper 1, experiments A and C) | YA 784 / 197, Aging 897 / 225 |
| `ya_{train,test}_set_v2.parquet`, `aging_{train,test}_set_v2.parquet` | cortico-subcortical atlas, 116 regions (Paper 1, experiments B and D; Papers 2 and 3) | YA 780 / 196, Aging 957 / 240 |
| `ya_{train,test}_set_v3.parquet` | v2 with task regression of the task runs (`_taskreg-canonical`); rest unchanged (Paper 1 supplement) | YA 780 / 196 |

Check a split file with:

```bash
python scripts/summarize_data.py data/ya_train_set_v2.parquet data/aging_train_set_v2.parquet --sample
```
