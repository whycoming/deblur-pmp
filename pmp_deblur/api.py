"""Top-level dispatch for PMP blind deblurring.

A2 input contract:
- y: float ndarray, values in [0, 1].
- shape (H, W) grayscale OR (H, W, 3) RGB (in RGB order; NOT cv2's BGR).
- Returns (kernel, latent) where latent matches y's shape and dtype.
"""
from __future__ import annotations

import numpy as np
import cv2

from pmp_deblur.core.solve import blind_deconv
from pmp_deblur.core.final_deconv import ringing_artifacts_removal


def deblur(
    y: np.ndarray,
    kernel_size: int,
    lambda_: float = 0.1,
    lambda_grad: float = 5e-3,
    lambda_tv: float = 1e-3,
    lambda_l0: float = 2e-4,
    weight_ring: float = 0,
    gamma_correct: float = 1.0,
    xk_iter: int = 5,
    k_thresh: int = 20,
    patch_r: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Blind deblurring with A2 grayscale/RGB dispatch."""
    if y.dtype.kind != "f":
        raise ValueError(f"y must be a float array, got dtype {y.dtype}")
    if y.min() < 0.0 or y.max() > 1.0:
        raise ValueError(f"y must be in [0, 1], got [{y.min()}, {y.max()}]")
    if y.ndim == 2:
        y_gray = y
    elif y.ndim == 3 and y.shape[2] == 3:
        # Convert via OpenCV BT.601 luminance (matches MATLAB rgb2gray)
        y_u8 = (y * 255).astype(np.uint8)
        y_gray = cv2.cvtColor(y_u8, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    else:
        raise ValueError(f"y must be (H, W) or (H, W, 3); got shape {y.shape}")

    kernel, _ = blind_deconv(
        y_gray,
        lambda_=lambda_, lambda_grad=lambda_grad,
        kernel_size=kernel_size, xk_iter=xk_iter,
        k_thresh=k_thresh, patch_r=patch_r, gamma_correct=gamma_correct,
    )
    latent = ringing_artifacts_removal(y, kernel, lambda_tv, lambda_l0, weight_ring)
    return kernel, latent
