#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HCP Dataset Registry
====================
Main source of truth for all HCP dataset constants: conditions,
labels, run lengths, NIfTI patterns, and class definitions.

Supports:
    ya     — HCP Young Adults   (22 - 37, 8 task classes)
    aging  — HCP Aging          (36 - 90, 4 task classes)

Usage:
    from lib.hcp_registry import get_dataset_cfg, REGISTRY

Author: Behnam Kazemivash
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class HCPDatasetConfig:
    """
    Immutable configuration for one HCP dataset variant.

    Attributes:
        name:           Human-readable dataset name.
        conditions:     Tuple of valid HCP condition strings.
        labels:         Condition string -> short task label.
        run_lengths:    Task label -> expected timepoints per run.
        nifti_pattern:  Glob pattern for preprocessed NIfTI files.
        default_time:   Fallback timepoints (used for resting-state).
        class_names:    Integer class index → uppercase task name.
        subject_hint:   Help text describing expected subject ID format.
        default_condition: Default condition string when none is specified.
        tr:             Repetition time in seconds (one dFC window step at stride 1).
        task_evs:       Task label -> default EV files for optional task
                        regression (lib/task_regression.py); block-level
                        EVs, FSL 3-column format. Empty = none defined.
    """
    name:              str
    conditions:        Tuple[str, ...]
    labels:            Dict[str, str]
    run_lengths:       Dict[str, int]
    nifti_pattern:     str
    default_time:      int
    class_names:       Dict[int, str]
    subject_hint:      str
    default_condition: str
    tr:                float
    task_evs:          Dict[str, Tuple[str, ...]] = field(default_factory=dict)


REGISTRY: Dict[str, HCPDatasetConfig] = {

    # --- HCP Young Adults ----------------------------------------------------
    "ya": HCPDatasetConfig(
        name = "HCP-YA",
        conditions = (
            "rfMRI_REST",
            "rfMRI_REST1_LR",      "rfMRI_REST1_RL",
            "rfMRI_REST2_LR",      "rfMRI_REST2_RL",
            "tfMRI_EMOTION_LR",    "tfMRI_EMOTION_RL",
            "tfMRI_GAMBLING_LR",   "tfMRI_GAMBLING_RL",
            "tfMRI_LANGUAGE_LR",   "tfMRI_LANGUAGE_RL",
            "tfMRI_MOTOR_LR",      "tfMRI_MOTOR_RL",
            "tfMRI_RELATIONAL_LR", "tfMRI_RELATIONAL_RL",
            "tfMRI_SOCIAL_LR",     "tfMRI_SOCIAL_RL",
            "tfMRI_WM_LR",         "tfMRI_WM_RL",
        ),
        labels = {
            "rfMRI_REST":           "rest",
            "rfMRI_REST1_LR":       "rest",       "rfMRI_REST1_RL":       "rest",
            "rfMRI_REST2_LR":       "rest",       "rfMRI_REST2_RL":       "rest",
            "tfMRI_EMOTION_LR":     "emotion",    "tfMRI_EMOTION_RL":     "emotion",
            "tfMRI_GAMBLING_LR":    "gambling",   "tfMRI_GAMBLING_RL":    "gambling",
            "tfMRI_LANGUAGE_LR":    "language",   "tfMRI_LANGUAGE_RL":    "language",
            "tfMRI_MOTOR_LR":       "motor",      "tfMRI_MOTOR_RL":       "motor",
            "tfMRI_RELATIONAL_LR":  "relational", "tfMRI_RELATIONAL_RL":  "relational",
            "tfMRI_SOCIAL_LR":      "social",     "tfMRI_SOCIAL_RL":      "social",
            "tfMRI_WM_LR":          "wm",         "tfMRI_WM_RL":          "wm",
        },
        run_lengths = {
            "rest":       1200,
            "emotion":     176,
            "gambling":    253,
            "language":    316,
            "motor":       284,
            "relational":  232,
            "social":      274,
            "wm":          405,
        },
        nifti_pattern     = "*_clean_rclean_tclean.nii.gz",
        default_time      = 1200,
        class_names       = {
            0: "REST", 1: "EMOTION", 2: "GAMBLING", 3: "LANGUAGE",
            4: "MOTOR", 5: "RELATIONAL", 6: "SOCIAL", 7: "WM",
        },
        subject_hint      = "HCP-YA subject ID (e.g. '123456')",
        default_condition = "rfMRI_REST",
        tr                = 0.72,
        # Block-level EVs of the HCP-YA task GLMs (MNINonLinear/Results/
        # tfMRI_*/EVs/).
        task_evs          = {
            "emotion":    ("fear.txt", "neut.txt"),
            "gambling":   ("win.txt", "loss.txt"),
            "language":   ("story.txt", "math.txt"),
            "motor":      ("cue.txt", "lf.txt", "lh.txt", "rf.txt", "rh.txt", "t.txt"),
            "relational": ("relation.txt", "match.txt"),
            "social":     ("mental.txt", "rnd.txt"),
            "wm":         ("0bk_body.txt", "0bk_faces.txt", "0bk_places.txt", "0bk_tools.txt",
                           "2bk_body.txt", "2bk_faces.txt", "2bk_places.txt", "2bk_tools.txt"),
        },
    ),

    # --- HCP Aging -----------------------------------------------------------
    "aging": HCPDatasetConfig(
        name = "HCP-Aging",
        conditions = (
            "rfMRI_REST",
            "rfMRI_REST1_AP", "rfMRI_REST1_PA",
            "rfMRI_REST2_AP", "rfMRI_REST2_PA",
            "tfMRI_CARIT_PA",
            "tfMRI_FACENAME_PA",
            "tfMRI_VISMOTOR_PA",
        ),
        labels = {
            "rfMRI_REST":        "rest",
            "rfMRI_REST1_AP":    "rest",  "rfMRI_REST1_PA":  "rest",
            "rfMRI_REST2_AP":    "rest",  "rfMRI_REST2_PA":  "rest",
            "tfMRI_CARIT_PA":    "carit",
            "tfMRI_FACENAME_PA": "facename",
            "tfMRI_VISMOTOR_PA": "vismotor",
        },
        run_lengths = {
            "rest":     478,
            "carit":    290,
            "facename": 335,
            "vismotor": 184,
        },
        nifti_pattern     = "*_clean_rclean_tclean.nii.gz",
        default_time      = 478,
        class_names       = {
            0: "REST", 1: "CARIT", 2: "FACENAME", 3: "VISMOTOR",
        },
        subject_hint      = "HCP-Aging subject ID (e.g. 'HCA######')",
        default_condition = "rfMRI_REST",
        tr                = 0.80,
        # No EV files in the preprocessed HCP-Aging release.
        task_evs          = {},
    ),
}


def get_dataset_cfg(dataset: str) -> HCPDatasetConfig:
    """
    Return the immutable config for the requested dataset key.

    Args:
        dataset: 'ya' | 'aging'

    Returns:
        HCPDatasetConfig

    Raises:
        ValueError: If dataset key is not in REGISTRY.
    """
    if dataset not in REGISTRY:
        raise ValueError(
            f"Unknown dataset '{dataset}'. "
            f"Available: {list(REGISTRY)}"
        )
    return REGISTRY[dataset]