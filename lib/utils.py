"""
utils.py

This module contains utility functions for various common operations.

Todo:
    * Implement segmented map plotting and evaluation metrics.
"""

import os, torch
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
from typing import Tuple
from scipy import ndimage
from scipy.stats import norm
from nibabel.nifti1 import Nifti1Image
from nilearn import image
from nilearn.masking import compute_epi_mask, apply_mask, unmask

class MinMaxNormalize:
    """Class to normalize input tensor using min-max normalization method.
    """
    def __call__(self, inp_: torch.Tensor) -> torch.Tensor:
        return (inp_ - inp_.min()) / (inp_.max() - inp_.min())

def get_peak_coordinate(inp_img: Nifti1Image, include_neg: bool = False) -> Tuple:
    """Function to find original/MNI coordinate of peak voxel in a 3D image.

    Args:
        inp_img (Nifti1Image): a 3D Niimg-like object
        include_neg (bool, optional): True if peak may be in negative values, otherwise False. Defaults to False.

    Raises:
        TypeError: if 'inp_img' is not a Niimg-like object

    Returns:
        Tuple: a tuple including real and MNI coordinates of peak voxel respectively.
    """
    if not hasattr(inp_img, 'get_fdata'):
        raise TypeError("Input image is not a valid Nifti1Image file, please check your input!")
    data = inp_img.get_fdata()
    assert data.ndim == 3, 'Input image must be a 3D tensor (x, y, z)'
    if include_neg:
        data = np.abs(data)
    key_points = ndimage.maximum_position(data)
    return key_points, image.coord_transform(*key_points, inp_img.affine)

def weights_init(m: nn.Module) -> None:
    """ Initialize model weights using xavier method

    Args:
        m (nn.Module): model layers
    """
    if isinstance(m, (nn.Conv3d, nn.Conv2d)):
        nn.init.xavier_normal_(m.weight, gain=.75)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)          
    elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d, nn.LayerNorm)):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def check_dirs(directories: list, nested: bool = True) -> list:
    """Check if directories exist and return a list of directories 
        that do not exist.

    Args:
        directories (list): List of directories to check.

    Returns:
        list: List of directories that do not exist.
    """
    if nested:
        directories = np.ravel(directories).tolist()
    not_found = [directory for directory in directories if not os.path.exists(directory)]
    return not_found

def plt_hist(data_: np.ndarray, **kwargs) -> None:
    """ Function to plot histogram of input data
    Args:
        data_ (np.ndarray): Input data for the histogram.
        **kwargs: Additional keyword arguments for plt.hist, such as alpha and color
    """
    data_ = data_.flatten()
    mu, std = norm.fit(data_)
    plt.hist(data_, bins=50, density=True, **kwargs)
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 100)
    p = norm.pdf(x, mu, std)
    plt.plot(x, p, 'k', linewidth=2)
    plt.title("Fit Values: {:.2f} and {:.2f}".format(mu, std))
    plt.show()

def load_img_data(path: str, 
              mask: str,
              proc: bool = True, 
              remove_outliers: bool = True) -> Nifti1Image:
    """Load, mask, and optionally preprocess a neuroimage data.

    Args:
        path (str): Path to the input NIfTI image file.
        mask (str): Path to the binary mask image file.
        proc (bool, optional): If True, zscore brain region. Defaults to True.
        remove_outliers (bool, optional): If True, clip voxel intensities to the 
                                        range [0, 3] to remove outliers. 
                                        Defaults to True.

    Returns:
        Nifti1Image: _description_
    """
    if path is None: return None
    mask_img = image.binarize_img(mask, copy_header=True)
    data = torch.from_numpy(apply_mask(path, mask_img).astype('float32'))
    if proc:
        data = (data - data.mean()) / data.std()  # normalize data   
    if remove_outliers:
        data.clamp_(0, 3)  # remove outliers: +/- 3 * sd
    return unmask(data.numpy(), mask_img)
