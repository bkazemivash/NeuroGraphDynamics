#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Network Units for the 116-ROI Cortico-Subcortical Atlas
=======================================================
Fixed mapping from the 116 columns of the stored cortico-subcortical dFC
(Schaefer 2018 100 parcels + Melbourne Subcortex Scale I, Tian et al. 2020)
to K = 22 network units: 17 Yeo networks + 5 subcortical groups,
hemispheres merged.

Usage:
    from lib.network_units import NetworkUnits
    nu = NetworkUnits()               # K = 22
    nu.roi_to_unit                    # LongTensor (116,)
    B = nu.block_average(fc)          # (..., 116, 116) -> (..., K, K)

Author: Behnam Kazemivash
"""

from __future__ import annotations

from typing import List

import torch


# Column order of the stored 116-ROI dFC. Cortical entries carry the
# 17-network label (hemisphere_network_region_index).
ROI_NAMES_116: List[str] = [
    "HIP-rh", "AMY-rh", "pTHA-rh", "aTHA-rh",
    "NAc-rh", "GP-rh", "PUT-rh", "CAU-rh",
    "HIP-lh", "AMY-lh", "pTHA-lh", "aTHA-lh",
    "NAc-lh", "GP-lh", "PUT-lh", "CAU-lh",
    "LH_DefaultC_PHC_1", "LH_VisCent_ExStr_1", "LH_VisPeri_ExStrInf_1", "LH_VisCent_ExStr_2",
    "LH_VisCent_Striate_1", "LH_VisPeri_StriCal_1", "LH_DorsAttnA_ParOcc_1", "LH_VisCent_ExStr_3",
    "LH_VisPeri_ExStrSup_1", "LH_SomMotB_Aud_1", "LH_SomMotB_S2_1", "LH_SomMotB_S2_2",
    "LH_SomMotB_Cent_1", "LH_SomMotA_1", "LH_SomMotA_2", "LH_DorsAttnA_TempOcc_1",
    "LH_DorsAttnB_PostC_1", "LH_DorsAttnA_SPL_1", "LH_DorsAttnB_PostC_2", "LH_ContC_pCun_2",
    "LH_DorsAttnB_PostC_3", "LH_ContA_PFCl_2", "LH_DorsAttnB_FEF_1", "LH_SalVentAttnA_ParOper_1",
    "LH_SalVentAttnA_Ins_1", "LH_SalVentAttnA_Ins_2", "LH_SalVentAttnB_PFCl_1", "LH_SalVentAttnB_PFCmp_1",
    "LH_SalVentAttnA_ParMed_1", "LH_SalVentAttnA_FrMed_1", "LH_LimbicB_OFC_1", "LH_LimbicA_TempPole_1",
    "LH_LimbicA_TempPole_2", "LH_ContA_IPS_1", "LH_ContA_PFCl_1", "LH_ContC_pCun_1",
    "LH_ContC_Cingp_1", "LH_DefaultB_Temp_1", "LH_DefaultB_Temp_2", "LH_TempPar_1",
    "LH_DefaultB_IPL_1", "LH_DefaultB_PFCv_1", "LH_DefaultB_PFCv_2", "LH_DefaultA_PFCm_1",
    "LH_ContB_PFClv_1", "LH_DefaultB_PFCd_1", "LH_DefaultB_PFCl_1", "LH_DefaultA_PFCd_1",
    "LH_DefaultC_Rsp_1", "LH_DefaultA_pCunPCC_1", "RH_DefaultC_PHC_1", "RH_VisCent_ExStr_1",
    "RH_DorsAttnA_TempOcc_1", "RH_VisCent_ExStr_2", "RH_VisPeri_StriCal_1", "RH_VisPeri_ExStrInf_1",
    "RH_VisCent_ExStr_3", "RH_VisPeri_ExStrSup_1", "RH_SomMotB_Aud_1", "RH_SomMotB_S2_1",
    "RH_SomMotB_S2_2", "RH_SomMotB_Cent_1", "RH_SomMotA_1", "RH_SomMotA_2",
    "RH_SomMotA_3", "RH_SomMotA_4", "RH_DorsAttnA_ParOcc_1", "RH_DorsAttnB_PostC_1",
    "RH_ContA_IPS_1", "RH_DorsAttnA_SPL_1", "RH_DorsAttnB_PostC_2", "RH_ContA_PFCl_2",
    "RH_DorsAttnB_FEF_1", "RH_TempPar_3", "RH_SalVentAttnA_ParOper_1", "RH_SalVentAttnA_Ins_1",
    "RH_SalVentAttnA_ParMed_1", "RH_SalVentAttnA_FrMed_1", "RH_LimbicB_OFC_1", "RH_LimbicA_TempPole_1",
    "RH_SalVentAttnB_IPL_1", "RH_ContB_IPL_1", "RH_ContB_PFClv_1", "RH_ContA_PFCl_1",
    "RH_SalVentAttnB_PFCl_1", "RH_ContB_PFCld_1", "RH_ContC_Cingp_1", "RH_SalVentAttnB_PFCmp_1",
    "RH_ContC_pCun_1", "RH_DefaultA_IPL_1", "RH_ContB_Temp_1", "RH_TempPar_1",
    "RH_TempPar_2", "RH_DefaultB_PFCv_1", "RH_DefaultB_PFCv_2", "RH_DefaultA_PFCm_1",
    "RH_DefaultB_PFCd_1", "RH_DefaultA_PFCd_1", "RH_DefaultC_Rsp_1", "RH_DefaultA_pCunPCC_1",
]

SUBCORTICAL_GROUPS = {
    "HIP": "Hippocampus", "AMY": "Amygdala",
    "pTHA": "Thalamus", "aTHA": "Thalamus",
    "CAU": "Striatum", "PUT": "Striatum", "NAc": "Striatum",
    "GP": "Pallidum",
}

# Fixed unit order: 17 cortical networks (Yeo order), then 5 subcortical.
UNIT_NAMES: List[str] = [
    "VisCent", "VisPeri", "SomMotA", "SomMotB", "DorsAttnA", "DorsAttnB",
    "SalVentAttnA", "SalVentAttnB", "LimbicA", "LimbicB", "ContA", "ContB",
    "ContC", "DefaultA", "DefaultB", "DefaultC", "TempPar",
    "Amygdala", "Hippocampus", "Thalamus", "Striatum", "Pallidum",
]
N_CORTICAL_UNITS = 17


def roi_unit_name(roi: str) -> str:
    """Network unit name of one ROI label from ROI_NAMES_116."""
    if roi.endswith(("-rh", "-lh")):
        return SUBCORTICAL_GROUPS[roi.split("-")[0]]
    return roi.split("_")[1]


class NetworkUnits:
    """
    Region-to-unit index and block-averaging operator.

    Attributes:
        unit_names:   list of K unit names
        roi_to_unit:  LongTensor (R,) unit index of each ROI
        assign:       FloatTensor (K, R) one-hot assignment
        is_cortical:  BoolTensor (K,)
    """

    def __init__(self, n_rois: int = 116):
        if n_rois != len(ROI_NAMES_116):
            raise ValueError(
                f"Network units are defined for the 116-ROI "
                f"cortico-subcortical atlas only, got n_rois={n_rois}."
            )
        self.unit_names  = list(UNIT_NAMES)
        self.n_units     = len(UNIT_NAMES)
        idx = [UNIT_NAMES.index(roi_unit_name(r)) for r in ROI_NAMES_116]
        self.roi_to_unit = torch.tensor(idx, dtype=torch.long)
        self.assign      = torch.zeros(self.n_units, n_rois)
        self.assign[self.roi_to_unit, torch.arange(n_rois)] = 1.0
        self.is_cortical = torch.arange(self.n_units) < N_CORTICAL_UNITS

        # Block-average weights excluding self-pairs (i == j), so the
        # within-unit entry B_kk is the mean correlation between distinct
        # regions of unit k.
        pair = torch.ones(n_rois, n_rois)                       # (R, R)
        pair.fill_diagonal_(0.0)
        counts = self.assign @ pair @ self.assign.T             # (K, K)
        if (counts == 0).any():
            raise RuntimeError("A network unit has fewer than 2 regions.")
        self.pair_mask    = pair
        self.block_counts = counts

    def unit_sizes(self) -> torch.Tensor:
        return self.assign.sum(dim=1)

    def block_average(self, fc: torch.Tensor) -> torch.Tensor:
        """
        Signed block-averaged connectivity between network units.

            B_kl = mean_{i in k, j in l, i != j} C_ij

        Args:
            fc: (..., R, R)
        Returns:
            (..., K, K)
        """
        A    = self.assign.to(fc)
        mask = self.pair_mask.to(fc)
        return (A @ (fc * mask) @ A.T) / self.block_counts.to(fc)

    def pool_nodes(self, h: torch.Tensor) -> torch.Tensor:
        """
        Mean-pool node embeddings within each unit.

        Args:
            h: (..., R, d)
        Returns:
            (..., K, d)
        """
        A = self.assign.to(h)
        return (A @ h) / A.sum(dim=1, keepdim=True)
