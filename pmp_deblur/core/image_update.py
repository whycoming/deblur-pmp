"""Image update sub-problem from Wen 2021 PMP: deblur_tv_pmpr.

This module solves the image-given-kernel sub-problem with PMP sparsity + L0
gradient regularization via continuation on alpha. Faithful port of
`deblur_tv_pmpr.m` from FWen/deblur-pmp. See spec section "Algorithm reference"
for the equations.
"""
from __future__ import annotations

import numpy as np

from pmp_deblur.core.pmp import find_min_pixels
from pmp_deblur.utils.fft_helpers import psf2otf


def deblur_tv_pmpr(
    Im: np.ndarray,
    kernel: np.ndarray,
    lambda_: float,
    mu: float,
    opts: dict,
) -> np.ndarray:
    """Inner image-update solver. Returns S (same shape as Im).

    Args:
        Im: blurred-and-boundary-wrapped image (H, W), float64 in [0, ~1].
        kernel: current blur kernel (k_h, k_w), sum approx 1.
        lambda_: PMP regularization weight. If 0, PMP step is skipped.
        mu: L0 gradient regularization weight.
        opts: dict with keys 's' (current pyramid level), 'scales' (total levels),
              'r' (PMP patch radius).
    """
    M, N = Im.shape
    otfFh = psf2otf(np.array([[1.0, -1.0]]), (M, N))
    otfFv = psf2otf(np.array([[1.0], [-1.0]]), (M, N))
    otfKER = psf2otf(kernel, (M, N))

    denKER = np.abs(otfKER) ** 2
    denGrad = np.abs(otfFh) ** 2 + np.abs(otfFv) ** 2
    Fk_FI = np.conj(otfKER) * np.fft.fft2(Im)

    S = Im.copy()
    alpha = 2.0 * mu
    alpha_max = 1e5
    K = 3
    kappa = 2

    s_cur = opts["s"]
    s_total = opts["scales"]
    r = opts["r"]
    # MATLAB `if opts.s < opts.scales/2`. opts.s == 1 is the FINEST scale and
    # opts.s == scales the COARSEST (see solve.blind_deconv), so this condition is
    # true for the FINE scales -> hard-threshold; the coarse scales take the soft
    # (else) branch. Paper Sec III-C: soft at coarse, hard at fine.
    fine_scale = s_cur < s_total / 2.0

    while alpha < alpha_max:
        for _ in range(K):
            # --- PMP sub-problem (z-update) ---
            if lambda_ > 0:
                Z, Mask = find_min_pixels(S, r)
                z = Z[Mask > 0]
                if z.size > 0:
                    if fine_scale:
                        lambdat = min(max(lambda_, float(np.mean(np.abs(z)))), 0.1)
                        Z = np.where(np.abs(Z) < lambdat, 0.0, Z)
                    else:
                        # Faithful MATLAB form: Z = sign(Z) * max(Z - lambda, 0).
                        # For Z >= 0 this is the standard soft-threshold; for Z < 0
                        # (which can occur from FFT-solver overshoot at finer scales)
                        # max(Z - lambda, 0) = 0, so negatives are zeroed -- matching
                        # the MATLAB reference behavior.
                        Z = np.sign(Z) * np.maximum(Z - lambda_, 0.0)
                S = S * (1 - Mask) + Z * Mask

            # --- Gradient sub-problem (g-update) with L0 hard threshold ---
            Gh = np.concatenate([np.diff(S, axis=1), (S[:, :1] - S[:, -1:])], axis=1)
            Gv = np.concatenate([np.diff(S, axis=0), (S[:1, :] - S[-1:, :])], axis=0)
            t = (Gh ** 2 + Gv ** 2) < (mu / alpha)
            Gh = np.where(t, 0.0, Gh)
            Gv = np.where(t, 0.0, Gv)

            # --- I sub-problem (closed-form via FFT) ---
            gh = np.concatenate([(Gh[:, -1:] - Gh[:, :1]), -np.diff(Gh, axis=1)], axis=1)
            gv = np.concatenate([(Gv[-1:, :] - Gv[:1, :]), -np.diff(Gv, axis=0)], axis=0)
            Fs = (Fk_FI + alpha * np.fft.fft2(gh + gv)) / (denKER + alpha * denGrad)
            S = np.real(np.fft.ifft2(Fs))

        alpha *= kappa

    return S
