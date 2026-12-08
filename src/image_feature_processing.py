import os
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion
import re



def normalize_in_mask(image, mask, lower_perc = 1, upper_perc = 99):
    intensities = image[mask]
    int_max = np.percentile(intensities,upper_perc)
    int_min = np.percentile(intensities,lower_perc)

    image_norm = (image - int_min)/(int_max - int_min)
    image_norm[image_norm > 1] = 1
    image_norm[image_norm < 0] = 0

    return image_norm

def binarize(image,int_min,int_max):
    lower_threshold = image >= int_min
    upper_threshold = image < int_max
    region = lower_threshold * upper_threshold
    image_bin = np.copy(image)
    image_bin[region]= 1
    image_bin[region==False] = 0
    return image_bin

def extract_borders(binary_image, diagonal= False):
    slices = np.size(binary_image,axis=0)
    border = np.copy(binary_image)
    # Perform binary erosion
    if diagonal:
        a = np.ones((3,3))
    else:
        a = np.zeros((3,3))
        a[:,1] = 1
        a[1,:] = 1
    if len(binary_image.shape) == 3:
        slices = np.size(binary_image,axis=0)
        for slice in range(slices):
            eroded = binary_erosion(binary_image[slice,:,:],structure=a.astype(binary_image.dtype))
    
            # Subtract eroded image from original to get the border
            border[slice,:,:] = binary_image[slice,:,:] - eroded
    else:
        eroded = binary_erosion(binary_image,structure=a.astype(binary_image.dtype))
        border = binary_image - eroded

    return border


def crop_mask(image, mask,dim = '3D'):
    """
    Crop a 3D image and mask to the bounding box of the nonzero region in the mask.
    
    Args:
        image3d (np.array): 3D binary image (depth, height, width)
        mask3d (np.array): 3D binary mask (same shape as image3d)
    
    Returns:
        cropped_image, cropped_mask: both cropped to minimal bounding box
    """
    assert image.shape == mask.shape, "Image and mask must have the same shape"
    
    if dim == '3D':
        coords = np.argwhere(mask)
        if coords.size == 0:
            raise ValueError("Mask is empty")
    
        start = coords.min(axis=0)
        end = coords.max(axis=0) + 1  # for slicing
        cropped_image = image[start[0]:end[0], start[1]:end[1], start[2]:end[2]]
        cropped_mask = mask[start[0]:end[0], start[1]:end[1], start[2]:end[2]]
    else:
        cropped_image = []
        cropped_mask = []

        coords = np.argwhere(mask)
        start_slice = coords.min(axis=0)[0]
        end_slice = coords.max(axis=0)[0] + 1
        for slice in np.arange(start_slice,end_slice,1):
            coords_2D = np.argwhere(mask[slice, :, :])
            if coords_2D.size == 0:
                raise ValueError("Mask is empty")
    
            start = coords_2D.min(axis=0)
            end = coords_2D.max(axis=0) + 1  # for slicing

            cropped_image.append(image[slice, start[0]:end[0], start[1]:end[1]])
            cropped_mask.append(mask[slice, start[0]:end[0], start[1]:end[1]])

    
    return cropped_image, cropped_mask

def box_count_partial(binary_image, box_sizes):
    counts = []
    h, w = binary_image.shape
    for size in box_sizes:
        count = 0
        for i in range(0, h, size):
            for j in range(0, w, size):
                patch = binary_image[i:i+size, j:j+size]
                if np.any(patch):
                    count += 1
        counts.append(count)
    return counts

def fractal_dimension(binary_image, min_box_size=2, max_box_size=None, plot=False, ax=1):
    assert len(binary_image.shape) == 2

    if max_box_size is None:
        max_box_size = min(binary_image.shape) // 2

    sizes = 2 ** np.arange(int(np.log2(min_box_size)), int(np.log2(max_box_size)) + 1)
    #sizes = np.arange(4,int(max_box_size),4)
    counts = box_count_partial(binary_image, sizes)

    sizes = np.array(sizes)
    counts = np.array(counts)
    mask = counts > 0
    sizes = sizes[mask]
    counts = counts[mask]

    log_sizes = np.log(sizes)
    log_counts = np.log(counts)

    coeffs = np.polyfit(log_sizes, log_counts, 1)
    fd = -coeffs[0]

    return fd
