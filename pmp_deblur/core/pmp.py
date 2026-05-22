"""PMP — patch-wise minimal pixels prior (Wen 2021).

Port of `find_min_pixels.m` from FWen/deblur-pmp.

CRITICAL: this is a non-overlapping patch-wise argmin, NOT a sliding-window
minimum filter. Each pixel position belongs to exactly one patch, and exactly
one position per patch is selected (the patch's argmin).
"""
from __future__ import annotations

import numpy as np


def find_min_pixels(img: np.ndarray, patch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Partition `img` (H, W) into non-overlapping patches of size
    (patch_size, patch_size), clamped at the right/bottom borders. Return:

    - J: float array same shape as img, with the per-patch min value placed at
         that patch's argmin location and 0 elsewhere.
    - Mask: uint8 array same shape as img, 1 at each patch's argmin location and 0
            elsewhere.

    Faithful port of `find_min_pixels.m`: the second argument is the PATCH SIZE
    directly (NOT a radius). `blind_deconv.m` passes `opts.r = floor(0.025*mean(size))`
    here as the patch size, so e.g. a 255x255 image uses 6x6 patches.
    """
    if img.ndim != 2:
        raise ValueError(f"find_min_pixels expects 2D input, got shape {img.shape}")
    H, W = img.shape
    p = int(patch_size)
    J = np.zeros_like(img, dtype=img.dtype)
    Mask = np.zeros_like(img, dtype=np.uint8)
    for i0 in range(0, H, p):
        i1 = min(i0 + p, H)
        for j0 in range(0, W, p):
            j1 = min(j0 + p, W)
            patch = img[i0:i1, j0:j1]
            # MATLAB find_min_pixels.m: [val, idx] = min(patch(:)) flattens
            # COLUMN-major (Fortran), so on ties the lowest column-then-row index
            # wins. np.argmin defaults to row-major, which picks a different pixel
            # on ties (flat regions of the latent make ties non-rare).
            flat_idx = int(np.argmin(patch.flatten(order="F")))
            dj, di = divmod(flat_idx, patch.shape[0])
            ii, jj = i0 + di, j0 + dj
            J[ii, jj] = patch[di, dj]
            Mask[ii, jj] = 1
    return J, Mask
