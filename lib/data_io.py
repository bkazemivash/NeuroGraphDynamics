#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dFC Dataset for downstream projects.

Supports HCP-YA (8 classes), HCP-Aging (4 classes), or several cohorts
together in one dataset. Dataset identity is detected automatically from 
the parquet content. All dataset-specific constants (class names, run lengths,
TR) live in lib/hcp_registry.py. This module is responsible only for loading,
preprocessing, and serving samples.

Parquet Format:
   File_Path, Subject_ID, Age, Gender, Race, Ethnicity, State (class)

Author: Behnam Kazemivash
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, Tuple, Dict, Sequence, Union
from .hcp_registry import REGISTRY


class DynamicFunctionalConnectivityDataset(Dataset):
    """
    Dataset for dFC data.

    Single parquet (default, P1):
        Local labels (State), dataset-local age normalization, first
        max_timepoints windows. Returns a 5-tuple.

    Several parquets (one per cohort, e.g. [HCP-YA, HCP-Aging]):
        Labels are offset per cohort into one global index
        (HCP-YA 0-7, HCP-Aging 8-11), and each sample also returns its
        cohort index, so the classifier can restrict the softmax to the
        cohort's own classes. Returns a 6-tuple.

    Dataset identity (ya / aging) of each parquet is inferred from its
    number of unique classes.

    Truncation:
        When mixing tasks with different sequence lengths, set
        max_timepoints to the shortest task length so that all scalar
        trajectory features are comparable across classes.

        HCP-YA      multi-task: max_timepoints=147  (emotion)
        HCP-Aging   multi-task: max_timepoints=155  (vismotor)

        Truncation takes the FIRST max_timepoints windows — preserving
        onset-locked dynamics.

    Common time grid (tr_common):
        Windows are sampled every TR (stride 1), so cohorts differ in
        seconds per window (0.72 s vs 0.80 s). With tr_common set, every
        sample is mapped to max_timepoints windows at t_j = j * tr_common
        by linear interpolation between neighbouring windows (exact
        slicing when the cohort TR equals tr_common). Only the windows
        needed are read from disk.

    Args:
        data_file:          Parquet path, or a list of parquet paths (one
                            per cohort).
        root_dir:           Root directory for dFC files.
                            None = absolute paths from File_Path.
        transform:          Optional transform applied to raw dFC.
        normalize_age:      Normalize age to [0, 1] (default: True).
        max_timepoints:     Number of windows kept per sample.
        age_range:          (min, max) years for a fixed age normalization.
                            None = min/max of the loaded data.
        tr_common:          Seconds per window on a common time grid.
                            None = plain truncation.
        crop_len:           Windows per returned sequence, cut from the
                            max_timepoints windows. None = no crop.
                            Requires max_timepoints.
        crop_mode:          'onset' (windows 0..crop_len-1) or 'random'
                            (a new start in 0..max_timepoints-crop_len at
                            every call; training augmentation).
        run_start:          'onset' (default: the first windows of each run)
                            or 'random' (training augmentation: the
                            max_timepoints windows start at a new random
                            position in the stored run at every call; the
                            length is unchanged, so per-sample normalization
                            statistics keep the same meaning). Runs with no
                            spare windows always start at 0.
        window_sample:      Project 3 Stage 0: return this many windows of the
                            full stored run instead of a sequence (native TR;
                            requires max_timepoints and tr_common None).
                            None = off (Project 1 and 2).
        window_mode:        'random' (new sorted positions at every call) or
                            'even' (evenly spaced over the run, deterministic).

    Returns:
        Tuple: (dfc, label, age, gender, subject_id[, cohort])
            dfc shape: (T, R, R) or (max_timepoints, R, R)
            cohort is included when several parquets are given
    """

    def __init__(
        self,
        data_file: Union[str, Sequence[str]],
        root_dir: Optional[str] = None,
        transform=None,
        normalize_age: bool = True,
        max_timepoints: Optional[int] = None,
        age_range: Optional[Sequence[float]] = None,
        tr_common: Optional[float] = None,
        crop_len: Optional[int] = None,
        crop_mode: str = "onset",
        run_start: str = "onset",
        window_sample: Optional[int] = None,
        window_mode: str = "random",
    ):
        files = ([data_file] if isinstance(data_file, (str, os.PathLike))
                 else list(data_file))
        self.multi_cohort   = len(files) > 1
        self.root_dir       = root_dir
        self.transform      = transform
        self.normalize_age  = normalize_age
        self.max_timepoints = max_timepoints
        self.tr_common      = None if tr_common is None else float(tr_common)
        self.crop_len       = None if crop_len is None else int(crop_len)
        self.crop_mode      = crop_mode
        if self.crop_len is not None:
            if max_timepoints is None or not 0 < self.crop_len <= max_timepoints:
                raise ValueError("crop_len must be in (0, max_timepoints].")
        if crop_mode not in ("onset", "random"):
            raise ValueError(f"crop_mode must be 'onset' or 'random', got '{crop_mode}'.")
        if run_start not in ("onset", "random"):
            raise ValueError(f"run_start must be 'onset' or 'random', got '{run_start}'.")
        if run_start == "random" and max_timepoints is None:
            raise ValueError("run_start='random' requires max_timepoints.")
        self.run_start      = run_start
        self.window_sample  = None if window_sample is None else int(window_sample)
        self.window_mode    = window_mode
        if window_mode not in ("random", "even"):
            raise ValueError(f"window_mode must be 'random' or 'even', got '{window_mode}'.")
        if self.window_sample is not None and (max_timepoints is not None or tr_common is not None):
            raise ValueError("window_sample reads full runs: max_timepoints and tr_common must be None.")

        # Validate max_timepoints
        if max_timepoints is not None:
            if not isinstance(max_timepoints, int) or max_timepoints < 1:
                raise ValueError(
                    f"max_timepoints must be a positive int, "
                    f"got {max_timepoints}"
                )
        if self.tr_common is not None and max_timepoints is None:
            raise ValueError("tr_common requires max_timepoints.")

        # Load each cohort; offset labels into one global index
        frames, self.cohorts, self.cohort_classes = [], [], []
        offset = 0
        for cohort_idx, path in enumerate(files):
            df = pd.read_parquet(path)
            required_cols = ['File_Path', 'Subject_ID', 'Age', 'Gender',
                             'Race', 'Ethnicity', 'State']
            missing = set(required_cols) - set(df.columns)
            if missing:
                raise ValueError(f"{path}: parquet missing required columns: {missing}")

            n_cls  = df['State'].nunique()
            cohort = self._detect_dataset_type(n_cls)
            if self.multi_cohort and (cohort == "unknown" or cohort in self.cohorts):
                raise ValueError(f"{path}: cohort '{cohort}' unknown or repeated.")
            if cohort in REGISTRY:
                n_cls = len(REGISTRY[cohort].class_names)

            df['Cohort'] = cohort_idx
            df['Label']  = df['State'].astype(int) + offset
            self.cohorts.append(cohort)
            self.cohort_classes.append(list(range(offset, offset + n_cls)))
            offset += n_cls
            frames.append(df)

        if self.multi_cohort:
            self.data = pd.concat(frames, ignore_index=True)
            self.data['Subject_ID'] = self.data['Subject_ID'].astype(str)
            self.n_classes = offset
        else:
            self.data = frames[0]
            self.n_classes = self.data['State'].nunique()
        self.dataset_type = "+".join(self.cohorts)

        # Windows to read per cohort (common grid needs a few extra)
        self._n_read = {}
        for cohort in self.cohorts:
            tr = self._cohort_tr(cohort)
            if self.tr_common is None or abs(tr - self.tr_common) < 1e-9:
                self._n_read[cohort] = max_timepoints
            else:
                self._n_read[cohort] = int(np.floor(
                    (max_timepoints - 1) * self.tr_common / tr)) + 2

        # Encode gender: M=1, F=0
        self.data['Gender_encoded'] = self.data['Gender'].map(
            {'M': 1, 'F': 0}
        )
        if self.data['Gender_encoded'].isna().any():
            raise ValueError(
                "Some Gender values could not be encoded (expected M/F only)"
            )

        # Age normalization — fixed range if given, otherwise the min/max
        # of the loaded data (dataset-local).
        if normalize_age:
            if age_range is not None:
                self.age_min, self.age_max = map(float, age_range)
            else:
                self.age_min = self.data['Age'].min()
                self.age_max = self.data['Age'].max()
            self.data['Age_normalized'] = (
                (self.data['Age'] - self.age_min)
                / (self.age_max - self.age_min)
            )

    @staticmethod
    def _detect_dataset_type(n_classes: int) -> str:
        """
        Infer dataset type from number of unique classes.

        Matches against REGISTRY entries by class count:
            ya     -> 8 classes
            aging  -> 4 classes

        Falls back to 'unknown' for unrecognised class counts.
        """
        for key, cfg in REGISTRY.items():
            if n_classes == len(cfg.class_names):
                return key
        return "unknown"

    def _cohort_tr(self, cohort: str) -> float:
        if self.tr_common is None:
            return float("nan")
        if cohort not in REGISTRY:
            raise ValueError(f"tr_common needs a known cohort, got '{cohort}'.")
        return REGISTRY[cohort].tr

    @property
    def dataset_name(self) -> str:
        """Human-readable dataset name (e.g. 'HCP-YA', 'HCP-YA + HCP-Aging')."""
        names = [REGISTRY[c].name if c in REGISTRY else "Unknown"
                 for c in self.cohorts]
        return " + ".join(names)

    @property
    def class_names(self) -> Dict[int, str]:
        """
        Integer → uppercase task name. Several cohorts: global index with a
        cohort prefix (e.g. 8 → 'AG_REST').
        """
        if not self.multi_cohort:
            cohort = self.cohorts[0]
            if cohort in REGISTRY:
                return REGISTRY[cohort].class_names
            return {i: str(i) for i in range(self.n_classes)}
        names = {}
        for cohort, classes in zip(self.cohorts, self.cohort_classes):
            prefix = "YA" if cohort == "ya" else "AG"
            for local, global_idx in enumerate(classes):
                names[global_idx] = f"{prefix}_{REGISTRY[cohort].class_names[local]}"
        return names

    @property
    def class_names_list(self) -> list[str]:
        """Ordered list of class name strings (index = class integer)."""
        return [self.class_names[i] for i in range(self.n_classes)]

    def __len__(self) -> int:
        return len(self.data)

    def _to_common_grid(self, dfc: np.ndarray, tr: float, sid) -> np.ndarray:
        """Map (T, R, R) on a grid of step tr to the common grid."""
        if abs(tr - self.tr_common) < 1e-9:
            return dfc[: self.max_timepoints]
        pos = np.arange(self.max_timepoints) * self.tr_common / tr
        i0  = np.floor(pos).astype(int)
        w   = (pos - i0)[:, None, None]
        if i0[-1] + 1 >= dfc.shape[0]:
            raise ValueError(
                f"Subject {sid}: {dfc.shape[0]} windows too short for "
                f"{self.max_timepoints} windows at {self.tr_common}s from {tr}s."
            )
        return (1.0 - w) * dfc[i0] + w * dfc[i0 + 1]

    def __getitem__(self, idx: int) -> Tuple:
        if torch.is_tensor(idx):
            idx = idx.tolist()
        if self.window_sample is not None:
            return self.make_item(idx, self.sample_windows(idx))
        start = None if self.run_start == "random" else 0
        dfc = self.grid_sequence(idx, start=start)   # (max_timepoints, R, R)
        if self.crop_len is not None:
            start = 0
            if self.crop_mode == "random":
                start = int(torch.randint(0, dfc.shape[0] - self.crop_len + 1, (1,)))
            dfc = dfc[start:start + self.crop_len]
        return self.make_item(idx, dfc)

    def make_item(self, idx: int, dfc: np.ndarray) -> Tuple:
        """Sample tuple for row idx with the given (T, R, R) sequence."""
        row        = self.data.iloc[idx]
        dfc        = torch.from_numpy(np.ascontiguousarray(dfc)).float()
        label      = int(row['Label'])
        age        = float(
            row['Age_normalized'] if self.normalize_age else row['Age']
        )
        gender     = int(row['Gender_encoded'])
        subject_id = row['Subject_ID']

        if self.multi_cohort:
            return dfc, label, age, gender, subject_id, int(row['Cohort'])
        return dfc, label, age, gender, subject_id

    def file_path(self, idx: int) -> str:
        """dFC file of row idx (joined with root_dir when set)."""
        path = self.data.iloc[idx]['File_Path']
        return os.path.join(self.root_dir, path) if self.root_dir else path

    def sample_windows(self, idx: int) -> np.ndarray:
        """window_sample windows of the full run of row idx, (n, R, R)."""
        arr = np.load(self.file_path(idx), mmap_mode='r')
        T, n = arr.shape[0], self.window_sample
        if self.window_mode == "random":
            t = torch.randperm(T)[:n].sort().values.numpy()
        else:
            t = np.unique(np.linspace(0, T - 1, n).round().astype(int))
        if len(t) < n:                                   # run shorter than n windows
            t = np.resize(t, n)
        return np.asarray(arr[t], dtype=np.float32)

    def grid_sequence(self, idx: int, start: Optional[int] = 0) -> np.ndarray:
        """
        Uncropped sequence of row idx, on the common grid if set.

        Args:
            start: first stored window read (0 = run onset); None = random
                   start in 0..(stored windows − windows needed).
        """
        row    = self.data.iloc[idx]
        cohort = self.cohorts[int(row['Cohort'])]
        n_read = self._n_read[cohort]

        dfc_path = self.file_path(idx)

        # Memory-mapped: only the windows kept below are read from disk
        dfc = np.load(dfc_path, mmap_mode='r')   # (T, R, R)
        if start is None:
            room  = 0 if n_read is None else max(dfc.shape[0] - n_read, 0)
            start = int(torch.randint(0, room + 1, (1,)))
        if start:
            dfc = dfc[start:]

        # Keep n_read windows from the start (run onset by default): equal
        # length across tasks keeps trajectory features comparable
        if n_read is not None:
            if dfc.shape[0] < n_read:
                raise ValueError(
                    f"Subject {row['Subject_ID']}: sequence length "
                    f"{dfc.shape[0]} < required windows {n_read}. "
                    f"Check preprocessing or reduce max_timepoints."
                )
            dfc = dfc[:n_read]
        dfc = np.array(dfc)                      # materialize the kept windows

        if self.transform:
            dfc = self.transform(dfc)
        if self.tr_common is not None:
            dfc = self._to_common_grid(dfc, self._cohort_tr(cohort),
                                       row['Subject_ID'])
        return dfc

    def get_demographics(self) -> Dict:
        """Return demographic statistics."""
        return {
            'dataset_name':   self.dataset_name,
            'dataset_type':   self.dataset_type,
            'n_samples':      len(self),
            'n_subjects':     self.data['Subject_ID'].nunique(),
            'n_classes':      self.n_classes,
            'class_names':    self.class_names,
            'max_timepoints': self.max_timepoints,
            'age_mean':       self.data['Age'].mean(),
            'age_std':        self.data['Age'].std(),
            'age_range':      (self.data['Age'].min(), self.data['Age'].max()),
            'gender_dist':    self.data['Gender'].value_counts().to_dict(),
            'state_dist':     (
                self.data['Label'].value_counts().sort_index().to_dict()
            ),
        }

    def get_class_weights(self) -> torch.Tensor:
        """
        Compute inverse-frequency class weights for imbalanced datasets.

        Returns:
            torch.Tensor: Normalized class weights, shape (n_classes,)
        """
        counts  = self.data['Label'].value_counts().sort_index()
        weights = 1.0 / counts.values
        weights = weights / weights.sum()
        return torch.FloatTensor(weights)


def subject_split(subject_ids: Sequence, val_frac: float = 0.2,
                  seed: int = 42) -> Tuple[set, set]:
    """
    Subject-level train/val split: a subject's runs go entirely to one side.

    Subjects are sorted in their stored type (so integer IDs keep numeric
    order), shuffled with the seed, and the first int(n x val_frac) go to
    val. This is the rule Project 1 and 2 were trained with.

    Returns:
        (train_subjects, val_subjects) as sets of str
    """
    subjects = np.array(sorted(set(subject_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n_val = int(len(subjects) * val_frac)
    return set(map(str, subjects[n_val:])), set(map(str, subjects[:n_val]))


def run_lengths(paths: Sequence[str]) -> np.ndarray:
    """Stored windows of each dFC file (memory-mapped: reads the header only)."""
    return np.array([np.load(p, mmap_mode='r').shape[0] for p in paths], dtype=np.int64)


class LatentCache:
    """
    Frozen encoder states of full runs for one split (Project 3), written once by
    scripts/train_staged.py --stage cache and shared by every dynamics model.

    Files:
        <dir>/<split>_x.npy     (N, K, d) float32, runs concatenated
        <dir>/<split>_meta.npz  offsets (n_runs + 1,), labels, subject_ids, ages,
                                file_paths, class_names, window_dt, encoder_ckpt
    """

    def __init__(self, cache_dir: str, split: str):
        meta = np.load(os.path.join(cache_dir, f"{split}_meta.npz"), allow_pickle=False)
        self.x = np.load(os.path.join(cache_dir, f"{split}_x.npy"), mmap_mode='r')
        self.offsets     = meta['offsets']
        self.labels      = meta['labels']
        self.subject_ids = meta['subject_ids']
        self.ages        = meta['ages']
        self.file_paths  = meta['file_paths']
        self.class_names = [str(c) for c in meta['class_names']]
        self.window_dt   = float(meta['window_dt'])
        self.encoder_ckpt = str(meta['encoder_ckpt'])
        if self.offsets[-1] != self.x.shape[0]:
            raise ValueError(f"{split}: offsets end at {self.offsets[-1]}, "
                             f"x has {self.x.shape[0]} windows.")

    @property
    def n_runs(self) -> int:
        return len(self.offsets) - 1

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def run(self, i: int) -> np.ndarray:
        """(T_i, K, d) states of run i."""
        return np.asarray(self.x[self.offsets[i]:self.offsets[i + 1]])

    def runs_of(self, labels: Sequence[int]) -> np.ndarray:
        """Indices of the runs whose label is in labels."""
        return np.flatnonzero(np.isin(self.labels, list(labels)))


class LatentSegments:
    """
    Runs of a LatentCache held on one device, with random fixed-length segments
    (training) and evenly spaced segments (evaluation). Project 3.

    Args:
        cache:      LatentCache
        classes:    class indices to keep (None = all)
        crop:       keep a fixed window of `crop` windows per run (random start
                    drawn once with crop_seed); None = full runs
        max_runs_per_class: keep at most this many runs of each class, drawn at random
                    with crop_seed (data-matched comparisons); None = all runs
    """

    def __init__(self, cache: LatentCache, device, classes=None, crop=None, crop_seed=0,
                 max_runs_per_class=None):
        runs = np.arange(cache.n_runs) if classes is None else cache.runs_of(classes)
        if max_runs_per_class is not None:
            rng = np.random.default_rng(crop_seed)
            runs = np.sort(np.concatenate([
                rng.permutation(runs[cache.labels[runs] == c])[:max_runs_per_class]
                for c in np.unique(cache.labels[runs])]))
        lens = cache.lengths[runs]
        start = np.zeros(len(runs), dtype=np.int64)
        if crop is not None:
            if (lens < crop).any():
                raise ValueError(f"crop {crop} longer than the shortest run ({lens.min()}).")
            start = (np.random.default_rng(crop_seed).random(len(runs))
                     * (lens - crop + 1)).astype(np.int64)
            lens = np.full(len(runs), crop)
        parts = [cache.x[cache.offsets[r] + s: cache.offsets[r] + s + n]
                 for r, s, n in zip(runs, start, lens)]
        self.X = torch.from_numpy(np.concatenate(parts)).to(device)        # (N, K, d)
        self.off = torch.as_tensor(np.concatenate([[0], np.cumsum(lens)[:-1]]), device=device)
        self.len = torch.as_tensor(lens, device=device)
        self.labels = torch.as_tensor(cache.labels[runs], device=device)
        self.run_of = torch.repeat_interleave(torch.arange(len(runs), device=device), self.len)
        self.classes = sorted(set(cache.labels[runs].tolist()))
        self.by_class = {c: torch.nonzero(self.labels == c).flatten() for c in self.classes}
        self.device = device

    @property
    def n_runs(self) -> int:
        return len(self.len)

    def run(self, i: int) -> torch.Tensor:
        return self.X[self.off[i]: self.off[i] + self.len[i]]

    def sample(self, B: int, L: int, balanced: bool = True):
        """B segments of L windows; balanced: class uniform, then run uniform."""
        if balanced:
            cls = torch.randint(0, len(self.classes), (B,)).tolist()
            r = torch.stack([self.by_class[self.classes[c]][
                torch.randint(0, len(self.by_class[self.classes[c]]), (1,))][0] for c in cls])
        else:
            r = torch.randint(0, self.n_runs, (B,), device=self.device)
        s = (torch.rand(B, device=self.device) * (self.len[r] - L + 1)).long()
        idx = (self.off[r] + s).unsqueeze(1) + torch.arange(L, device=self.device)
        return self.X[idx], self.labels[r]

    def eval_segments(self, L: int, per_run: int):
        """
        Evenly spaced segments of L windows per run (per_run=None: all non-overlapping
        segments). Returns x (S, L, K, d), labels (S,), run index (S,), start (S,).
        """
        xs, ys, rs, ss = [], [], [], []
        for i in range(self.n_runs):
            T = int(self.len[i])
            starts = (np.arange(0, T - L + 1, L) if per_run is None
                      else np.unique(np.linspace(0, T - L, per_run).round().astype(int)))
            for s in starts:
                xs.append(self.X[self.off[i] + s: self.off[i] + s + L])
                ys.append(int(self.labels[i])); rs.append(i); ss.append(int(s))
        t = lambda v: torch.tensor(v, device=self.device)
        return torch.stack(xs), t(ys), t(rs), t(ss)


def drop_windows(x: torch.Tensor, frac: float, seed: int = 0, burst: int = 1):
    """
    Irregular sampling for evaluation (Project 3): windows after the first go 
    missing, and a missing window repeats the last observed one (last 
    observation carried forward, so the path stays causal).

    Args:
        x:     (S, L, K, d) segments
        frac:  expected fraction of missing windows
        seed:  drop pattern seed
        burst: windows per gap; 1 = independent windows, > 1 = gaps of `burst`
               consecutive windows (as runs of scrubbed frames) starting with
               probability frac / burst, so about `frac` of windows go missing
    Returns:
        x with missing windows filled (S, L, K, d), and the observed mask (S, L)
    """
    S, L = x.shape[:2]
    g = torch.Generator().manual_seed(seed)
    if burst <= 1:
        obs = torch.rand(S, L, generator=g) >= frac
    else:
        start = (torch.rand(S, L, generator=g) < frac / burst).float()
        kernel = torch.ones(1, 1, burst)
        cover = torch.nn.functional.conv1d(start.unsqueeze(1), kernel, padding=burst - 1)[:, 0, :L]
        obs = cover == 0                                      # missing: within `burst` after a start
    obs[:, 0] = True
    idx = torch.where(obs, torch.arange(L).expand(S, L), torch.zeros(S, L, dtype=torch.long))
    idx = torch.cummax(idx, dim=1).values.to(x.device)
    filled = x.gather(1, idx.view(S, L, *([1] * (x.dim() - 2))).expand_as(x))
    return filled, obs.to(x.device)


class AddGaussianNoise:
    """Add Gaussian noise to dFC matrices."""

    def __init__(self, mean: float = 0., std: float = 0.01):
        self.mean = mean
        self.std  = std

    def __call__(self, dfc: np.ndarray) -> np.ndarray:
        return dfc + np.random.normal(self.mean, self.std, dfc.shape)


class RandomTimeWindowDropout:
    """
    Randomly drop a fraction of time windows (data augmentation).

    Note: Applied before truncation if both transform and max_timepoints
    are set. Ensure the sequence remains >= max_timepoints after dropout.
    """

    def __init__(self, p: float = 0.1):
        self.p = p

    def __call__(self, dfc: np.ndarray) -> np.ndarray:
        if np.random.rand() < self.p:
            n_windows = dfc.shape[0]
            n_drop    = max(1, int(n_windows * 0.1))
            keep_idx  = np.sort(
                np.random.choice(
                    n_windows, n_windows - n_drop, replace=False
                )
            )
            return dfc[keep_idx]
        return dfc
