"""Kernel update sub-problem from Wen 2021 PMP: estimate_psf via 20-iter CG.

Port of `estimate_psf.m` + `adjust_psf_center.m` from FWen/deblur-pmp (originally
Pan 2016 dark-channel code). Uses conjugate gradient on the FFT-domain normal
equations to recover the PSF from latent and blurred gradients.

CG implementation matches MATLAB `conjgrad.m` (Sunghyun Cho) byte-for-byte:
- Absolute residual tolerance `sqrt(sum(r**2)) < 1e-5` (NOT relative)
- Early termination when residual drops below tol
- Maximum 20 iterations

Previous scipy-based port used `rtol=atol=0` which forced all 20 iterations;
this can over-fit to numerical noise once the dominant eigenmodes have converged.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi

from pmp_deblur.utils.fft_helpers import psf2otf, otf2psf


def _conjgrad(x: np.ndarray, b: np.ndarray, max_iter: int, tol: float, apply_A) -> np.ndarray:
    """Faithful port of MATLAB conjgrad.m. All array ops on PSF-shape ndarrays."""
    r = b - apply_A(x)
    p = r
    rsold = float(np.sum(r * r))
    for _ in range(max_iter):
        Ap = apply_A(p)
        denom = float(np.sum(p * Ap))
        if denom == 0:
            break
        alpha = rsold / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rsnew = float(np.sum(r * r))
        if np.sqrt(rsnew) < tol:
            break
        p = r + (rsnew / rsold) * p
        rsold = rsnew
    return x


def estimate_psf(
    blurred_x: np.ndarray,
    blurred_y: np.ndarray,
    latent_x: np.ndarray,
    latent_y: np.ndarray,
    lambda_: float,
    psf_size: tuple[int, int],
) -> np.ndarray:
    """Solve (D_x^* D_x + D_y^* D_y + lambda I) k = D_x^* b_x + D_y^* b_y via CG."""
    M, N = blurred_x.shape
    latent_xf = np.fft.fft2(latent_x)
    latent_yf = np.fft.fft2(latent_y)
    blurred_xf = np.fft.fft2(blurred_x)
    blurred_yf = np.fft.fft2(blurred_y)

    b_f = np.conj(latent_xf) * blurred_xf + np.conj(latent_yf) * blurred_yf
    b = np.real(otf2psf(b_f, psf_size))

    m = np.abs(latent_xf) ** 2 + np.abs(latent_yf) ** 2

    def apply_A(x: np.ndarray) -> np.ndarray:
        x_f = psf2otf(x, (M, N))
        y = np.real(otf2psf(m * x_f, psf_size))
        return y + lambda_ * x

    psf = np.full(psf_size, 1.0 / (psf_size[0] * psf_size[1]), dtype=np.float64)
    psf = _conjgrad(psf, b, max_iter=20, tol=1e-5, apply_A=apply_A)

    # MATLAB final cleanup (estimate_psf.m lines 30-31):
    # psf(psf < max(psf(:))*0.05) = 0;  -- zeros small magnitudes (incl. small negatives)
    # psf = psf / sum(psf(:));            -- renormalize
    # Note MATLAB does NOT pre-clip negatives.
    if psf.max() > 0:
        psf = np.where(psf < 0.05 * psf.max(), 0.0, psf)
        psf = psf / psf.sum()
    return psf


def adjust_psf_center(psf: np.ndarray) -> np.ndarray:
    """Shift PSF so its centroid is at the geometric center of the array."""
    H, W = psf.shape
    yy, xx = np.mgrid[0:H, 0:W]
    s = psf.sum()
    if s <= 0:
        return psf
    cy = (psf * yy).sum() / s
    cx = (psf * xx).sum() / s
    dy = int(round((H - 1) / 2.0 - cy))
    dx = int(round((W - 1) / 2.0 - cx))
    shifted = np.zeros_like(psf)
    src_y_slice = slice(max(0, -dy), H - max(0, dy))
    dst_y_slice = slice(max(0, dy), H - max(0, -dy))
    src_x_slice = slice(max(0, -dx), W - max(0, dx))
    dst_x_slice = slice(max(0, dx), W - max(0, -dx))
    shifted[dst_y_slice, dst_x_slice] = psf[src_y_slice, src_x_slice]
    return shifted


def prune_disconnected(psf: np.ndarray, threshold: float = 0.1) -> np.ndarray:
    """Zero out connected components whose total mass < threshold."""
    binary = psf > 0
    labels, n = ndi.label(binary, structure=np.ones((3, 3)))
    out = psf.copy()
    for lbl in range(1, n + 1):
        mask = labels == lbl
        if psf[mask].sum() < threshold:
            out[mask] = 0
    return out
