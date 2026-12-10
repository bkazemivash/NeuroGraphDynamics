#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dFC Dataset for Classification and Regression

Supports both HCP-YA (8 classes) and HCP-Aging (4 classes) for task
classification, and can also be used for age prediction as a regression
target. Dataset identity is detected automatically from the parquet
content — no manual flag required.

All dataset-specific constants (class names, run lengths) live in
lib/hcp_registry.py. This module is responsible only for loading,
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
from typing import Optional, Tuple, Dict
import matplotlib.pyplot as plt
from .hcp_registry import REGISTRY


class DynamicFunctionalConnectivityDataset(Dataset):
    """
    Dataset for dFC data supporting both HCP-YA and HCP-Aging.

    Dataset identity (ya / aging / merged) is inferred automatically from
    the number of unique classes in the parquet — no manual flag needed.

    Truncation:
        When mixing tasks with different sequence lengths, set
        max_timepoints to the shortest task length so that all scalar
        trajectory features are comparable across classes.

        HCP-YA      multi-task: max_timepoints=147  (emotion)
        HCP-Aging   multi-task: max_timepoints=155  (vismotor)
        HCP-Merged  regression: max_timepoints=449  (rest)

        Truncation takes the FIRST max_timepoints windows — preserving
        onset-locked dynamics.

    Args:
        data_file (str):            Path to parquet metadata file.
        root_dir (str, optional):   Root directory for dFC files.
                                    None = absolute paths from File_Path.
        transform (callable):       Optional transform applied to raw dFC.
        normalize_age (bool):       Normalize age to [0, 1] (default: True).
                                    Normalization is dataset-local — YA and
                                    Aging ranges are each normalized
                                    independently.
        max_timepoints (int, optional): Truncate sequences to this length.

    Returns:
        Tuple: (dfc, label, age, gender, subject_id)
            dfc shape: (T, R, R) or (max_timepoints, R, R) if truncated
    """

    def __init__(
        self,
        data_file: str,
        root_dir: Optional[str] = None,
        transform=None,
        normalize_age: bool = True,
        max_timepoints: Optional[int] = None,
    ):
        self.data           = pd.read_parquet(data_file)
        self.root_dir       = root_dir
        self.transform      = transform
        self.normalize_age  = normalize_age
        self.max_timepoints = max_timepoints

        # Validate required columns
        required_cols = ['File_Path', 'Subject_ID', 'Age', 'Gender',
                         'Race', 'Ethnicity', 'State']
        missing = set(required_cols) - set(self.data.columns)
        if missing:
            raise ValueError(f"Parquet missing required columns: {missing}")

        # Validate max_timepoints
        if max_timepoints is not None:
            if not isinstance(max_timepoints, int) or max_timepoints < 1:
                raise ValueError(
                    f"max_timepoints must be a positive int, "
                    f"got {max_timepoints}"
                )

        # Encode gender: M=1, F=0
        self.data['Gender_encoded'] = self.data['Gender'].map(
            {'M': 1, 'F': 0}
        )
        if self.data['Gender_encoded'].isna().any():
            raise ValueError(
                "Some Gender values could not be encoded (expected M/F only)"
            )

        # Age normalization — dataset-local so YA and Aging are each
        # normalized within their own age range independently.
        # For merged datasets (age prediction), normalization spans
        # the full combined range automatically.
        if normalize_age:
            self.age_min = self.data['Age'].min()
            self.age_max = self.data['Age'].max()
            self.data['Age_normalized'] = (
                (self.data['Age'] - self.age_min)
                / (self.age_max - self.age_min)
            )

        self.n_classes    = self.data['State'].nunique()
        self.dataset_type = self._detect_dataset_type()

    def _detect_dataset_type(self) -> str:
        """
        Infer dataset type from number of unique classes.

        Matches against REGISTRY entries by class count:
            ya     → 8 classes
            aging  → 4 classes
            merged → 1 class  (REST only, for age prediction)

        Falls back to 'unknown' for unrecognised class counts.
        """
        for key, cfg in REGISTRY.items():
            if self.n_classes == len(cfg.class_names):
                return key
        return "unknown"

    @property
    def dataset_name(self) -> str:
        """Human-readable dataset name (e.g. 'HCP-YA', 'HCP-Aging')."""
        if self.dataset_type in REGISTRY:
            return REGISTRY[self.dataset_type].name
        return "Unknown"

    @property
    def class_names(self) -> Dict[int, str]:
        """Integer → uppercase task name for the detected dataset."""
        if self.dataset_type in REGISTRY:
            return REGISTRY[self.dataset_type].class_names
        return {i: str(i) for i in range(self.n_classes)}

    @property
    def class_names_list(self) -> list[str]:
        """Ordered list of class name strings (index = class integer)."""
        return [self.class_names[i] for i in range(self.n_classes)]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple:
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.data.iloc[idx]

        dfc_path = row['File_Path']
        if self.root_dir:
            dfc_path = os.path.join(self.root_dir, dfc_path)

        dfc = np.load(dfc_path)   # (T, R, R)

        # Truncate to first max_timepoints frames — preserves onset-locked
        # dynamics and ensures comparable trajectory features across tasks
        if self.max_timepoints is not None:
            if dfc.shape[0] < self.max_timepoints:
                raise ValueError(
                    f"Subject {row['Subject_ID']}: sequence length "
                    f"{dfc.shape[0]} < max_timepoints {self.max_timepoints}. "
                    f"Check preprocessing or reduce max_timepoints."
                )
            dfc = dfc[:self.max_timepoints]

        if self.transform:
            dfc = self.transform(dfc)

        dfc        = torch.from_numpy(dfc).float()
        label      = int(row['State'])
        age        = float(
            row['Age_normalized'] if self.normalize_age else row['Age']
        )
        gender     = int(row['Gender_encoded'])
        subject_id = row['Subject_ID']

        return dfc, label, age, gender, subject_id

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
                self.data['State'].value_counts().sort_index().to_dict()
            ),
        }

    def get_class_weights(self) -> torch.Tensor:
        """
        Compute inverse-frequency class weights for imbalanced datasets.

        Returns:
            torch.Tensor: Normalized class weights, shape (n_classes,)
        """
        counts  = self.data['State'].value_counts().sort_index()
        weights = 1.0 / counts.values
        weights = weights / weights.sum()
        return torch.FloatTensor(weights)

    def display_info(self, figsize: Tuple[int, int] = (15, 10)) -> None:
        """Visualise dataset statistics."""
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        fig.suptitle(
            f'Dataset Statistics — {self.dataset_name}',
            fontsize=16, fontweight='bold',
        )

        unique_states = sorted(self.data['State'].unique())
        n_classes     = len(unique_states)
        names         = self.class_names

        # Age distribution
        axes[0, 0].hist(self.data['Age'], bins=20, color='skyblue',
                        edgecolor='black')
        axes[0, 0].set_xlabel('Age (years)')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_title('Age Distribution')
        axes[0, 0].axvline(
            self.data['Age'].mean(), color='red', linestyle='--',
            label=f"Mean: {self.data['Age'].mean():.1f}"
        )
        axes[0, 0].legend()

        # Gender distribution
        gender_counts = self.data['Gender'].value_counts()
        axes[0, 1].bar(gender_counts.index, gender_counts.values,
                       color=['lightcoral', 'lightblue'], edgecolor='black')
        axes[0, 1].set_xlabel('Gender')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_title('Gender Distribution')
        for i, v in enumerate(gender_counts.values):
            axes[0, 1].text(i, v + 5, str(v), ha='center',
                            fontweight='bold')

        # Class distribution
        state_counts = self.data['State'].value_counts().sort_index()
        colors       = plt.cm.Set3(range(n_classes))
        xlabels      = [names.get(s, f'Class {s}') for s in state_counts.index]
        axes[0, 2].bar(xlabels, state_counts.values,
                       color=colors, edgecolor='black')
        axes[0, 2].set_ylabel('Count')
        axes[0, 2].set_title('Class Distribution')
        axes[0, 2].tick_params(axis='x', rotation=45)
        for i, v in enumerate(state_counts.values):
            axes[0, 2].text(i, v + 5, str(v), ha='center',
                            fontweight='bold')

        # Age by class
        colors_state = plt.cm.tab10(range(n_classes))
        for i, state in enumerate(unique_states):
            state_ages = self.data[self.data['State'] == state]['Age']
            axes[1, 0].hist(
                state_ages, bins=15, alpha=0.6,
                label=names.get(state, f'Class {state}'),
                edgecolor='black', color=colors_state[i],
            )
        axes[1, 0].set_xlabel('Age (years)')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title('Age Distribution by Class')
        axes[1, 0].legend()

        # Age by gender
        for gender in ['M', 'F']:
            gender_ages = self.data[self.data['Gender'] == gender]['Age']
            axes[1, 1].hist(gender_ages, bins=15, alpha=0.6,
                            label=gender, edgecolor='black')
        axes[1, 1].set_xlabel('Age (years)')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].set_title('Age Distribution by Gender')
        axes[1, 1].legend()

        # Summary text
        axes[1, 2].axis('off')
        male_ages       = self.data[self.data['Gender'] == 'M']['Age']
        female_ages     = self.data[self.data['Gender'] == 'F']['Age']
        class_dist_text = '\n'.join(
            [f'  {names.get(s, s)}: {c}' for s, c in state_counts.items()]
        )
        trunc_str = (
            f"{self.max_timepoints}" if self.max_timepoints
            else "None (no truncation)"
        )
        summary_text = f"""
        Summary Statistics
        {'='*30}

        Dataset:         {self.dataset_name}
        Total Samples:   {len(self.data)}
        Unique Subjects: {self.data['Subject_ID'].nunique()}
        max_timepoints:  {trunc_str}

        Age (Overall):
          Range: {self.data['Age'].min():.0f} - {self.data['Age'].max():.0f}
          Mean ± Std: {self.data['Age'].mean():.1f} ± {self.data['Age'].std():.1f}

        Age (Male):
          Range: {male_ages.min():.0f} - {male_ages.max():.0f}
          Mean ± Std: {male_ages.mean():.1f} ± {male_ages.std():.1f}

        Age (Female):
          Range: {female_ages.min():.0f} - {female_ages.max():.0f}
          Mean ± Std: {female_ages.mean():.1f} ± {female_ages.std():.1f}

        Gender:
          Male:   {(self.data['Gender'] == 'M').sum()}
          Female: {(self.data['Gender'] == 'F').sum()}

        Classes ({n_classes} total): {class_dist_text}
        """
        axes[1, 2].text(0.05, 0.5, summary_text, fontsize=10,
                        verticalalignment='center',
                        fontfamily='monospace')
        plt.tight_layout()
        plt.show()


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


if __name__ == "__main__":
    print("\n 🚨 Smoke test on DynamicFunctionalConnectivityDataset.\n")

    test_cases = [
        ('~/Projects/NeuroGraphDynamics/data/ya_train_set.parquet',     'HCP-YA'),
        ('~/Projects/NeuroGraphDynamics/data/aging_train_set.parquet',  'HCP-Aging'),
        ('~/Projects/NeuroGraphDynamics/data/merged_train_set.parquet', 'HCP-Merged'),
    ]

    for parquet, label in test_cases:
        path = os.path.expanduser(parquet)
        if not os.path.exists(path):
            print(f"  Skipping {label} — file not found: {path}\n")
            continue

        print(f"[ {label} ]")
        dataset = DynamicFunctionalConnectivityDataset(
            data_file=path, normalize_age=True,
        )
        print(f"  Dataset name   : {dataset.dataset_name}")
        print(f"  Detected type  : {dataset.dataset_type}")
        print(f"  Samples        : {len(dataset)}")
        print(f"  Classes        : {dataset.n_classes}")
        print(f"  Class names    : {dataset.class_names_list}")
        demo = dataset.get_demographics()
        print(f"  Age range      : {demo['age_range']}")
        print(f"  Gender dist    : {demo['gender_dist']}")
        print()
        dataset.display_info()