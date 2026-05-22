"""Salient gradient selection for kernel estimation.

Faithful port of `threshold_pxpy_v1.m` from FWen/deblur-pmp/cho_code/ (originally
from Pan 2014 CVPR text-deblurring code; the histogram-by-quadrant threshold is
the Cho & Lee SIGGRAPH 2009 §3.2 heuristic).

The routine returns thresholded horizontal and vertical gradients of the latent
estimate. The threshold is found per orientation quadrant so the kernel-update
step receives a direction-balanced gradient subset — critical for asymmetric /
motion blurs, where a global top-N magnitude threshold biases the estimate
toward whichever direction has the strongest edges.

Output gradients use the same `conv2(., [-1 1; 0 0], 'valid')` / `conv2(., [-1 0; 1 0], 'valid')`
convention used elsewhere in the inner loop (matching shape (H-1, W-1) and the
sign convention of `Bx`, `By` in `blind_deconv_main`).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d

_DX = np.array([[-1.0, 1.0], [0.0, 0.0]])
_DY = np.array([[-1.0, 0.0], [1.0, 0.0]])


def threshold_pxpy_v1(latent: np.ndarray, psf_size, threshold: float | None = None):
    """Return (px, py, threshold) — direction-balanced thresholded gradients.

    Args:
        latent: image (H, W).
        psf_size: int or (kh, kw) — used to scale the target gradient count.
        threshold: if provided, reuse it and decay (threshold/1.1) on return.
            If None, compute adaptively via 4-quadrant gradient histogram.

    Returns:
        px, py: thresholded gradients, shape (H-1, W-1), matching
            `convolve2d(latent, dx, mode='valid')`.
        threshold: float (potentially decayed when reused).
    """
    b_estimate_threshold = threshold is None
    if b_estimate_threshold:
        threshold = 0.0

    px = convolve2d(latent, _DX, mode="valid")
    py = convolve2d(latent, _DY, mode="valid")
    pm = px * px + py * py

    if b_estimate_threshold:
        max_psf = max(psf_size) if isinstance(psf_size, (tuple, list)) else int(psf_size)
        th_target = max(max_psf * 20, 10)

        with np.errstate(divide="ignore", invalid="ignore"):
            pd = np.arctan(py / px)
        # MATLAB 4 angular quadrants
        q1 = (pd >= 0) & (pd < np.pi / 4)
        q2 = (pd >= np.pi / 4) & (pd < np.pi / 2)
        q3 = (pd >= -np.pi / 4) & (pd < 0)
        q4 = (pd >= -np.pi / 2) & (pd < -np.pi / 4)

        # Bin edges: 0, 6e-5, ..., < 2.0 (matching MATLAB `0:0.00006:2`).
        pm_steps = np.arange(0.0, 2.0, 6e-5)
        # Per-quadrant cumulative count from the top of the magnitude range.
        cumulants = []
        for q in (q1, q2, q3, q4):
            counts, _ = np.histogram(pm[q], bins=pm_steps)
            cumulants.append(np.cumsum(counts[::-1]))
        min_at_t = np.minimum.reduce(cumulants)  # length = len(pm_steps) - 1

        # First index t (0-based) where every quadrant has accumulated >= th_target.
        idx = int(np.searchsorted(min_at_t, th_target, side="left"))
        if idx >= len(min_at_t):
            # Even the smallest threshold (bin 0) doesn't satisfy: keep threshold = 0
            # so nothing gets masked. Matches MATLAB behaviour when the for-loop falls through.
            threshold = 0.0
        else:
            # MATLAB pm_steps(end - t + 1) with t = idx + 1 (1-based) and
            # end = len(pm_steps) maps to Python pm_steps[len(pm_steps) - idx - 1].
            threshold = float(pm_steps[len(pm_steps) - idx - 1])

    # Thresholding mask. If everything is below threshold, shrink it.
    m = pm < threshold
    while m.all() and threshold > 0:
        threshold *= 0.81
        m = pm < threshold

    px = np.where(m, 0.0, px)
    py = np.where(m, 0.0, py)

    if not b_estimate_threshold:
        threshold = threshold / 1.1

    return px, py, threshold
