#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dFC Dataset for Binary and Multi-Class Classification

Parquet Format:
   File_Path, Subject_ID, Age, Gender, Race, Ethnicity, State (class)
    sub001_run4_PC_orig.npy, sub001, 64, M, ..., 1
    sub002_run1_PC_orig.npy, sub002, 28, F, ..., 0

HCP sequence lengths (for max_timepoints reference):
    Resting-state : 1200
    WM            :  376
    Language      :  287
    Social        :  245
    Motor         :  255
    Gambling      :  224
    Relational    :  203
    Emotion       :  147   ← shortest task; use for multi-task truncation

Author: Behnam Kazemivash
"""

import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, Tuple, Dict
import matplotlib.pyplot as plt


class DynamicFunctionalConnectivityDataset(Dataset):
    """
    Dataset for dFC data with demographics for studying life span changes.
    Supports both binary (class 0, 1) and multi-class (class 0, 1, 2, ...)
    classification.

    Truncation:
        When mixing tasks with different sequence lengths in the same
        experiment, set max_timepoints to the shortest task length so that
        all scalar trajectory features (path length, speed, etc.) are
        computed over the same time horizon and are directly comparable
        across classes.  For single-task experiments, leave it as None.

        HCP multi-task recommendation: max_timepoints=147 (emotion length).

        Truncation takes the FIRST max_timepoints windows — preserving the
        onset-locked dynamics that are most informative for classification.

    Args:
        data_file (str):             Path to parquet metadata file.
        root_dir (str, optional):    Root directory for dFC files. If None,
                                     uses absolute paths from File_Path column.
        transform (callable):        Optional transform applied to raw dFC array
                                     before tensor conversion.
        normalize_age (bool):        Normalise age to [0, 1] (default: True).
        max_timepoints (int, optional): Truncate all sequences to this length.
                                        None = no truncation (default).

    Returns:
        Tuple: (dfc, label, age, gender, subject_id)
            dfc shape: (T, R, R) or (max_timepoints, R, R) if truncated
    """

    # HCP dFC lengths for reference
    HCP_dFC_LENGTHS: Dict[str, int] = {
        'rest':       1200,
        'wm':          376,
        'language':    287,
        'social':      245,
        'motor':       255,
        'gambling':    224,
        'relational':  203,
        'emotion':     147,
    }

    def __init__(
        self,
        data_file: str,
        root_dir: Optional[str] = None,
        transform=None,
        normalize_age: bool = True,
        max_timepoints: Optional[int] = None,
    ):
        self.data = pd.read_parquet(data_file)
        self.root_dir = root_dir
        self.transform = transform
        self.normalize_age = normalize_age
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

        # Encode gender to numeric (M=1, F=0)
        self.data['Gender_encoded'] = self.data['Gender'].map(
            {'M': 1, 'F': 0}
        )
        if self.data['Gender_encoded'].isna().any():
            raise ValueError(
                "Some Gender values could not be encoded (expected M/F only)"
            )

        # Normalize age if requested
        if normalize_age:
            self.age_min = self.data['Age'].min()
            self.age_max = self.data['Age'].max()
            self.data['Age_normalized'] = (
                (self.data['Age'] - self.age_min)
                / (self.age_max - self.age_min)
            )

        # Number of unique classes
        self.n_classes = self.data['State'].nunique()

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple:
        if torch.is_tensor(idx):
            idx = idx.tolist()

        row = self.data.iloc[idx]

        # Load dFC data
        dfc_path = row['File_Path']
        if self.root_dir:
            dfc_path = os.path.join(self.root_dir, dfc_path)

        dfc = np.load(dfc_path)   # (T, R, R)

        # Truncate to max_timepoints if specified
        # Takes the first max_timepoints windows — preserves onset-locked
        # dynamics and ensures all scalar trajectory features are computed
        # over identical time horizons across tasks and subjects.
        if self.max_timepoints is not None:
            if dfc.shape[0] < self.max_timepoints:
                raise ValueError(
                    f"Subject {row['Subject_ID']}: sequence length "
                    f"{dfc.shape[0]} < max_timepoints {self.max_timepoints}. "
                    f"Check preprocessing or reduce max_timepoints."
                )
            dfc = dfc[:self.max_timepoints]   # (max_timepoints, R, R)

        # Apply transform if provided
        if self.transform:
            dfc = self.transform(dfc)

        # Convert to tensor
        dfc = torch.from_numpy(dfc).float()

        # Label
        label = int(row['State'])

        # Covariates
        age = float(
            row['Age_normalized'] if self.normalize_age else row['Age']
        )
        gender     = int(row['Gender_encoded'])
        subject_id = row['Subject_ID']

        return dfc, label, age, gender, subject_id

    def get_demographics(self) -> Dict:
        """Return demographic statistics."""
        return {
            'n_samples':   len(self),
            'n_subjects':  self.data['Subject_ID'].nunique(),
            'n_classes':   self.n_classes,
            'max_timepoints': self.max_timepoints,
            'age_mean':    self.data['Age'].mean(),
            'age_std':     self.data['Age'].std(),
            'age_range':   (self.data['Age'].min(), self.data['Age'].max()),
            'gender_dist': self.data['Gender'].value_counts().to_dict(),
            'state_dist':  (
                self.data['State'].value_counts().sort_index().to_dict()
            ),
        }

    def get_class_weights(self) -> torch.Tensor:
        """
        Compute inverse-frequency class weights for imbalanced datasets.

        Returns:
            torch.Tensor: Normalised class weights, shape (n_classes,)
        """
        counts  = self.data['State'].value_counts().sort_index()
        weights = 1.0 / counts.values
        weights = weights / weights.sum()
        return torch.FloatTensor(weights)

    def display_info(self, figsize: Tuple[int, int] = (15, 10)) -> None:
        """Visualise dataset statistics with plots."""
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        fig.suptitle('Dataset Statistics', fontsize=16, fontweight='bold')

        unique_states = sorted(self.data['State'].unique())
        n_classes     = len(unique_states)

        # 1. Age distribution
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

        # 2. Gender distribution
        gender_counts = self.data['Gender'].value_counts()
        axes[0, 1].bar(gender_counts.index, gender_counts.values,
                       color=['lightcoral', 'lightblue'], edgecolor='black')
        axes[0, 1].set_xlabel('Gender')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_title('Gender Distribution')
        for i, v in enumerate(gender_counts.values):
            axes[0, 1].text(i, v + 5, str(v), ha='center',
                            fontweight='bold')

        # 3. Class distribution
        state_counts = self.data['State'].value_counts().sort_index()
        colors = plt.cm.Set3(range(n_classes))
        axes[0, 2].bar(
            [f'Class {s}' for s in state_counts.index],
            state_counts.values, color=colors, edgecolor='black'
        )
        axes[0, 2].set_ylabel('Count')
        axes[0, 2].set_title('Class Distribution')
        axes[0, 2].tick_params(axis='x', rotation=45)
        for i, v in enumerate(state_counts.values):
            axes[0, 2].text(i, v + 5, str(v), ha='center',
                            fontweight='bold')

        # 4. Age by class
        colors_state = plt.cm.tab10(range(n_classes))
        for i, state in enumerate(unique_states):
            state_ages = self.data[self.data['State'] == state]['Age']
            axes[1, 0].hist(state_ages, bins=15, alpha=0.6,
                            label=f'Class {state}', edgecolor='black',
                            color=colors_state[i])
        axes[1, 0].set_xlabel('Age (years)')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].set_title('Age Distribution by Class')
        axes[1, 0].legend()

        # 5. Age by gender
        for gender in ['M', 'F']:
            gender_ages = self.data[self.data['Gender'] == gender]['Age']
            axes[1, 1].hist(gender_ages, bins=15, alpha=0.6,
                            label=gender, edgecolor='black')
        axes[1, 1].set_xlabel('Age (years)')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].set_title('Age Distribution by Gender')
        axes[1, 1].legend()

        # 6. Summary text
        axes[1, 2].axis('off')
        male_ages   = self.data[self.data['Gender'] == 'M']['Age']
        female_ages = self.data[self.data['Gender'] == 'F']['Age']
        class_dist_text = '\n'.join(
            [f'  Class {s}: {c}' for s, c in state_counts.items()]
        )
        trunc_str = (f"{self.max_timepoints}" if self.max_timepoints
                     else "None (no truncation)")
        summary_text = f"""
        Summary Statistics
        {'='*30}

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
                np.random.choice(n_windows, n_windows - n_drop, replace=False)
            )
            return dfc[keep_idx]
        return dfc


if __name__ == "__main__":
    # --- Smoke tests -----------------------------------
    print(" 🚨 Quick test on DynamicFunctionalConnectivityDataset.\n")
    try:
        dataset = DynamicFunctionalConnectivityDataset(
            data_file=os.path.expanduser(
                '~/Projects/NeuroGraphDynamics/data/ya_train_set.parquet'
            ),
            normalize_age=False,
            max_timepoints=147,   # multi-task: truncate to emotion length
        )
        print(f"Dataset size:      {len(dataset)}")
        print(f"Number of classes: {dataset.n_classes}")
        print(f"max_timepoints:    {dataset.max_timepoints}")

        dfc, label, age, gender, subject_id = dataset[0]
        print(f"\nSample 0:")
        print(f"  dFC shape:  {dfc.shape}")
        print(f"  Label:      {label}")
        print(f"  Age:        {age}")
        print(f"  Gender:     {gender}")
        print(f"  Subject ID: {subject_id}")

        assert dfc.shape[0] == 147, (
            f"Expected T=147, got {dfc.shape[0]}"
        )
        print("\n  Truncation ✓")

        demographics = dataset.get_demographics()
        print("\nDemographics:")
        for k, v in demographics.items():
            print(f"  {k}: {v}")

        weights = dataset.get_class_weights()
        print(f"\nClass weights: {weights}")

        dataset.display_info()

    except Exception as e:
        print(f"Unexpected error: {type(e).__name__} - {e}")