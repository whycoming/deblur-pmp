"""Final non-blind deconvolution: anisotropic TV-L2 (ADM) + optional L0 ringing path.

Faithful port of `ringing_artifacts_removal.m` + `deblurring_adm_aniso.m` +
`L0Restoration.m` + `bilateral_filter.m` from FWen/deblur-pmp (Pan 2014 recipe).

The TV step is `deblurring_adm_aniso` (ADM/Split-Bregman, ANISOTROPIC TV, beta
decreasing from 1/lambda down to 1e-3) -- NOT a generic isotropic half-quadratic
TV. This determines the final image (and thus PSNR) for every weight_ring==0
image, which is the common case.
"""
from __future__ import annotations

import numpy as np

from pmp_deblur.utils.fft_helpers import psf2otf, opt_fft_size, wrap_boundary_liu

_FX = np.array([[1.0, -1.0]])
_FY = np.array([[1.0], [-1.0]])


def _cyclic_dx(I: np.ndarray) -> np.ndarray:
    """[diff(I,1,2), I(:,1) - I(:,end)] -- cyclic forward difference along columns."""
    return np.concatenate([np.diff(I, axis=1), I[:, :1] - I[:, -1:]], axis=1)


def _cyclic_dy(I: np.ndarray) -> np.ndarray:
    """[diff(I,1,1); I(1,:) - I(end,:)] -- cyclic forward difference along rows."""
    return np.concatenate([np.diff(I, axis=0), I[:1, :] - I[-1:, :]], axis=0)


def _deblurring_adm_aniso(B: np.ndarray, k: np.ndarray, lambda_: float) -> np.ndarray:
    """Anisotropic TV-L2 deblurring via ADM (alpha=1). Port of deblurring_adm_aniso.m.

    Operates on the already-boundary-padded image B (no internal padding).
    """
    m, n = B.shape
    beta = 1.0 / lambda_
    beta_min = 0.001
    otfk = psf2otf(k, (m, n))
    Nomin1 = np.conj(otfk) * np.fft.fft2(B)
    Denom1 = np.abs(otfk) ** 2
    Denom2 = np.abs(psf2otf(_FX, (m, n))) ** 2 + np.abs(psf2otf(_FY, (m, n))) ** 2

    I = B.copy()
    Ix = _cyclic_dx(I)
    Iy = _cyclic_dy(I)
    while beta > beta_min:
        gamma = 1.0 / (2.0 * beta)
        Denom = Denom1 + gamma * Denom2
        # alpha == 1: anisotropic soft-threshold on Ix and Iy separately
        Wx = np.maximum(np.abs(Ix) - beta * lambda_, 0.0) * np.sign(Ix)
        Wy = np.maximum(np.abs(Iy) - beta * lambda_, 0.0) * np.sign(Iy)
        Wxx = np.concatenate([Wx[:, -1:] - Wx[:, :1], -np.diff(Wx, axis=1)], axis=1)
        Wxx = Wxx + np.concatenate([Wy[-1:, :] - Wy[:1, :], -np.diff(Wy, axis=0)], axis=0)
        Fyout = (Nomin1 + gamma * np.fft.fft2(Wxx)) / Denom
        I = np.real(np.fft.ifft2(Fyout))
        Ix = _cyclic_dx(I)
        Iy = _cyclic_dy(I)
        beta = beta / 2.0
    return I


def _l0_restoration(Im: np.ndarray, kernel: np.ndarray, lambda_: float, kappa: float = 2.0) -> np.ndarray:
    """L0-regularized deconvolution. Port of L0Restoration.m (pads internally)."""
    H, W = Im.shape
    kh, kw = kernel.shape
    Im = wrap_boundary_liu(Im, opt_fft_size((H + kh - 1, W + kw - 1)))
    S = Im.copy()
    N, M = Im.shape
    betamax = 1e5
    otfFx = psf2otf(_FX, (N, M))
    otfFy = psf2otf(_FY, (N, M))
    KER = psf2otf(kernel, (N, M))
    Den_KER = np.abs(KER) ** 2
    Denormin2 = np.abs(otfFx) ** 2 + np.abs(otfFy) ** 2
    Normin1 = np.conj(KER) * np.fft.fft2(S)
    beta = 2 * lambda_
    while beta < betamax:
        Denormin = Den_KER + beta * Denormin2
        h = _cyclic_dx(S)
        v = _cyclic_dy(S)
        t = (h ** 2 + v ** 2) < lambda_ / beta
        h = np.where(t, 0.0, h)
        v = np.where(t, 0.0, v)
        Normin2 = np.concatenate([h[:, -1:] - h[:, :1], -np.diff(h, axis=1)], axis=1)
        Normin2 = Normin2 + np.concatenate([v[-1:, :] - v[:1, :], -np.diff(v, axis=0)], axis=0)
        FS = (Normin1 + beta * np.fft.fft2(Normin2)) / Denormin
        S = np.real(np.fft.ifft2(FS))
        beta = beta * kappa
    return S[:H, :W]


def _bilateral_filter(img: np.ndarray, sigma_s: float, sigma: float) -> np.ndarray:
    """Grayscale bilateral filter. Port of bilateral_filter.m (d=1 path).

    boundary 'replicate' (np.pad edge), spatial Gaussian (sigma_s), range Gaussian
    (sigma). The spatial-weight normalization cancels in the final r_img / w_sum.
    """
    h, w = img.shape
    fr = int(np.ceil(sigma_s * 3))
    p_img = np.pad(img, fr, mode="edge")
    ax = np.arange(-fr, fr + 1)
    xx, yy = np.meshgrid(ax, ax)
    spatial_weight = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma_s ** 2))
    ss = sigma * sigma
    r_img = np.zeros((h, w))
    w_sum = np.zeros((h, w))
    for dy in range(-fr, fr + 1):
        for dx in range(-fr, fr + 1):
            w_s = spatial_weight[dy + fr, dx + fr]
            n_img = p_img[fr + dy: fr + dy + h, fr + dx: fr + dx + w]
            w_f = np.exp(-0.5 * ((img - n_img) ** 2) / ss)
            w_t = w_s * w_f
            r_img += n_img * w_t
            w_sum += w_t
    return r_img / w_sum


def ringing_artifacts_removal(
    y: np.ndarray, kernel: np.ndarray,
    lambda_tv: float = 1e-3, lambda_l0: float = 2e-4, weight_ring: float = 0,
) -> np.ndarray:
    """Per-channel final non-blind deconvolution. Port of ringing_artifacts_removal.m."""
    if y.ndim == 2:
        return _process_channel(y, kernel, lambda_tv, lambda_l0, weight_ring)
    elif y.ndim == 3:
        out = np.empty_like(y)
        for c in range(y.shape[2]):
            out[..., c] = _process_channel(y[..., c], kernel, lambda_tv, lambda_l0, weight_ring)
        return out
    else:
        raise ValueError(f"Expected 2D or 3D input, got {y.shape}")


def _process_channel(y, kernel, lambda_tv, lambda_l0, weight_ring):
    H, W = y.shape
    kh, kw = kernel.shape
    y_pad = wrap_boundary_liu(y, opt_fft_size((H + kh - 1, W + kw - 1)))
    latent_tv = _deblurring_adm_aniso(y_pad, kernel, lambda_tv)[:H, :W]
    if weight_ring == 0:
        return latent_tv
    latent_l0 = _l0_restoration(y_pad, kernel, lambda_l0, 2.0)[:H, :W]
    diff = latent_tv - latent_l0
    bf_diff = _bilateral_filter(diff, 3, 0.1)
    # MATLAB: result = Latent_tv - weight_ring * bf_diff
    return latent_tv - weight_ring * bf_diff
