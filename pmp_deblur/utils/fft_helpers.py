"""FFT-domain helpers ported from MATLAB Image Processing Toolbox + Liu boundary."""
from __future__ import annotations

import numpy as np
from scipy.fft import next_fast_len, dst, idst


def psf2otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Convert PSF to optical transfer function via zero-pad + circshift + fft2.

    Matches MATLAB Image Processing Toolbox `psf2otf` byte-for-byte:
    the circular shift is `-floor(size(psf)/2)`, based on the *original* PSF
    dimensions (NOT the padded dimensions). This is the most common reproduction bug.
    """
    psf = np.asarray(psf, dtype=np.float64)
    if np.all(psf == 0):
        return np.zeros(shape, dtype=np.complex128)
    if psf.shape[0] > shape[0] or psf.shape[1] > shape[1]:
        raise ValueError(f"PSF shape {psf.shape} exceeds target {shape}")

    inshape = psf.shape
    psf_pad = np.zeros(shape, dtype=np.float64)
    psf_pad[: inshape[0], : inshape[1]] = psf
    for axis, axis_size in enumerate(inshape):
        psf_pad = np.roll(psf_pad, -int(axis_size // 2), axis=axis)
    otf = np.fft.fft2(psf_pad)
    # Strip numerical-noise imaginary part if PSF is real and noise is negligible
    n_ops = np.sum(np.array(psf.shape) * np.log2(np.maximum(np.array(psf.shape), 2)))
    if np.max(np.abs(otf.imag)) <= n_ops * np.finfo(np.float64).eps:
        otf = otf.real.astype(np.complex128) + 0j
    return otf


def otf2psf(otf: np.ndarray, out_shape: tuple[int, int]) -> np.ndarray:
    """Inverse of psf2otf: ifft2 + circshift back + crop to out_shape."""
    in_shape = otf.shape
    psf = np.fft.ifft2(otf).real
    for axis, axis_size in enumerate(out_shape):
        psf = np.roll(psf, int(axis_size // 2), axis=axis)
    return psf[: out_shape[0], : out_shape[1]].copy()


def opt_fft_size(n):
    """Round up to a next FFT-friendly size with small prime factors (<= 7).

    Accepts int or sequence; returns the same type.
    """
    if np.isscalar(n):
        return next_fast_len(int(n))
    return tuple(next_fast_len(int(x)) for x in n)


def _solve_min_laplacian(boundary: np.ndarray) -> np.ndarray:
    """Fast Poisson (Laplace) solver via DST. Port of solve_min_laplacian (cho_code).

    Fills the interior of `boundary` with the harmonic function (Laplacian = 0)
    matching the fixed border values, using a 2D DST-I diagonalisation. The border
    (row 0, row -1, col 0, col -1) is preserved; the interior is overwritten.
    """
    H, W = boundary.shape
    bi = boundary.copy()
    bi[1:-1, 1:-1] = 0.0
    f_bp = np.zeros((H, W))
    f_bp[1:-1, 1:-1] = (
        -4.0 * bi[1:-1, 1:-1] + bi[1:-1, 2:] + bi[1:-1, :-2]
        + bi[:-2, 1:-1] + bi[2:, 1:-1]
    )
    f1 = -f_bp  # f (the source) is zero for pure boundary interpolation
    f2 = f1[1:-1, 1:-1]
    # 2D DST-I: along rows (axis=0) then columns (axis=1). scipy dst/idst type=1
    # are a matched inverse pair, so the eigenvalue solve is scale-invariant and
    # reproduces MATLAB dst(dst(.)')' / idst(idst(.)')'.
    f2sin = dst(dst(f2, type=1, axis=0), type=1, axis=1)
    x, y = np.meshgrid(np.arange(1, W - 1), np.arange(1, H - 1))
    denom = (2.0 * np.cos(np.pi * x / (W - 1)) - 2.0) + (2.0 * np.cos(np.pi * y / (H - 1)) - 2.0)
    f3 = f2sin / denom
    img_tt = idst(idst(f3, type=1, axis=0), type=1, axis=1)
    out = bi
    out[1:-1, 1:-1] = img_tt
    return out


def wrap_boundary_liu(img: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Boundary extension from Liu et al. for FFT-based deconvolution.

    Pads `img` from (H, W) to `target_shape = (H', W')` so the result is smoothly
    periodic. The interior (rows 0:H, cols 0:W) is preserved exactly. Faithful port
    of `wrap_boundary_liu.m` (cho_code), which fills the extension via a Laplace
    (membrane) solve, NOT linear interpolation. alpha is hardcoded to 1 (as in MATLAB).
    """
    H, W = img.shape[:2]
    Hp, Wp = target_shape
    if Hp == H and Wp == W:
        return img.copy()
    if img.ndim == 3:
        out = np.zeros((Hp, Wp, img.shape[2]), dtype=img.dtype)
        for c in range(img.shape[2]):
            out[..., c] = wrap_boundary_liu(img[..., c], target_shape)
        return out

    HG = img
    H_w = Hp - H
    W_w = Wp - W

    # r_A: vertical strip (2+H_w) x W; top/bottom rows = img's bottom/top boundaries,
    # left/right columns linearly seeded, interior solved by Laplace.
    r_A = np.zeros((2 + H_w, W))
    r_A[0, :] = HG[-1, :]
    r_A[-1, :] = HG[0, :]
    a = (np.arange(1, H_w + 1) - 1.0) / (H_w - 1)
    r_A[1:-1, 0] = (1 - a) * r_A[0, 0] + a * r_A[-1, 0]
    r_A[1:-1, -1] = (1 - a) * r_A[0, -1] + a * r_A[-1, -1]
    A = _solve_min_laplacian(r_A)

    # r_B: horizontal strip H x (2+W_w).
    r_B = np.zeros((H, 2 + W_w))
    r_B[:, 0] = HG[:, -1]
    r_B[:, -1] = HG[:, 0]
    a = (np.arange(1, W_w + 1) - 1.0) / (W_w - 1)
    r_B[0, 1:-1] = (1 - a) * r_B[0, 0] + a * r_B[0, -1]
    r_B[-1, 1:-1] = (1 - a) * r_B[-1, 0] + a * r_B[-1, -1]
    B = _solve_min_laplacian(r_B)

    # r_C: corner block (2+H_w) x (2+W_w), seeded from solved A and B.
    r_C = np.zeros((2 + H_w, 2 + W_w))
    r_C[0, :] = B[-1, :]
    r_C[-1, :] = B[0, :]
    r_C[:, 0] = A[:, -1]
    r_C[:, -1] = A[:, 0]
    C = _solve_min_laplacian(r_C)

    # Trim to the final blocks and assemble ret = [HG B; A C].
    A = A[:-2, :]          # H_w x W
    B = B[:, 1:-1]         # H x W_w
    C = C[1:-1, 1:-1]      # H_w x W_w
    top = np.concatenate([HG, B], axis=1)
    bot = np.concatenate([A, C], axis=1)
    return np.concatenate([top, bot], axis=0)
