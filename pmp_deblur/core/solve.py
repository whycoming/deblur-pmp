"""Multi-scale pyramid + alternating image/kernel update.

Combined port of `blind_deconv.m` (multi-scale) and `blind_deconv_main.m`
(alternating inner loop) from FWen/deblur-pmp.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import convolve2d
from scipy.ndimage import map_coordinates

from pmp_deblur.core.image_update import deblur_tv_pmpr
from pmp_deblur.core.kernel_update import estimate_psf, adjust_psf_center, prune_disconnected
from pmp_deblur.utils.fft_helpers import opt_fft_size, wrap_boundary_liu
from pmp_deblur.utils.edge_selection import threshold_pxpy_v1
from pmp_deblur.utils.matlab_imresize import imresize

# Pyramid downscale ratio (blind_deconv.m: ret = sqrt(0.5)).
RET = math.sqrt(0.5)


def _init_kernel(size: int) -> np.ndarray:
    """1x2 delta-like initial kernel. Port of init_kernel.m.

    MATLAB: k((size-1)/2, (size-1)/2:(size-1)/2+1) = 1/2 (1-indexed). With
    c = (size-1)//2, that is 0-indexed row c-1, cols c-1 and c.
    """
    k = np.zeros((size, size), dtype=np.float64)
    c = (size - 1) // 2
    k[c - 1, c - 1:c + 1] = 0.5
    return k


def _resize_kernel(k: np.ndarray, target_size: int) -> np.ndarray:
    """Resize kernel to (target_size, target_size). Port of resizeKer.m.

    MATLAB resizeKer(k, 1/ret, k1, k2): imresize by the scalar factor 1/ret
    (bicubic), clip negatives, then fixsize() trims/pads to the exact target
    size, then renormalize. NOT a direct imresize-to-target-shape.
    """
    out = imresize(k, scalar_scale=1.0 / RET, method="bicubic")
    out = np.where(out < 0, 0.0, out)
    out = _fixsize(out, target_size, target_size)
    s = out.sum()
    if s > 0:
        out = out / s
    return out


def _fixsize(f: np.ndarray, nk1: int, nk2: int) -> np.ndarray:
    """Port of fixsize.m: iteratively trim/pad to reach exactly (nk1, nk2).

    Trim removes the lighter (smaller row/col sum) edge; pad adds a zero
    row/col on the side away from the lighter edge.
    """
    k1, k2 = f.shape
    while k1 != nk1 or k2 != nk2:
        if k1 > nk1:
            s = f.sum(axis=1)
            f = f[1:, :] if s[0] < s[-1] else f[:-1, :]
        if k1 < nk1:
            s = f.sum(axis=1)
            tf = np.zeros((k1 + 1, f.shape[1]), dtype=f.dtype)
            if s[0] < s[-1]:
                tf[:k1, :] = f
            else:
                tf[1:k1 + 1, :] = f
            f = tf
        if k2 > nk2:
            s = f.sum(axis=0)
            f = f[:, 1:] if s[0] < s[-1] else f[:, :-1]
        if k2 < nk2:
            s = f.sum(axis=0)
            tf = np.zeros((f.shape[0], k2 + 1), dtype=f.dtype)
            if s[0] < s[-1]:
                tf[:, :k2] = f
            else:
                tf[:, 1:k2 + 1] = f
            f = tf
        k1, k2 = f.shape
    return f


def _down_sample(img: np.ndarray, ret: float) -> np.ndarray:
    """Levin-style Gaussian-then-resample downsample. Port of downSmpImC.m.

    Separable Gaussian (conv2 'valid') then interp2 BILINEAR on the grid
    [1:1/ret:N] (1-indexed), i.e. 0-indexed query points (0, 1/ret, 2/ret, ...)
    up to <= N-1. map_coordinates(order=1) is the bilinear equivalent.
    """
    if ret == 1.0:
        return img
    sig = 1.0 / np.pi * ret
    g0 = np.arange(-50, 51) * 2 * np.pi
    sf = np.exp(-0.5 * g0 ** 2 * sig ** 2)
    sf = sf / sf.sum()
    csf = np.cumsum(sf)
    csf = np.minimum(csf, csf[::-1])
    ii = csf > 0.05
    sf = sf[ii]
    img_filt = convolve2d(img, sf[None, :], mode="valid")
    img_filt = convolve2d(img_filt, sf[:, None], mode="valid")
    H, W = img_filt.shape
    step = 1.0 / ret
    gy = np.arange(int(np.floor((H - 1) / step)) + 1) * step
    gx = np.arange(int(np.floor((W - 1) / step)) + 1) * step
    YY, XX = np.meshgrid(gy, gx, indexing="ij")
    return map_coordinates(img_filt, [YY, XX], order=1, mode="nearest")


def _blind_deconv_main(
    blur_B: np.ndarray, k: np.ndarray, lambda_: float, lambda_grad: float,
    threshold: float, opts: dict,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Inner alternating loop at one pyramid level."""
    H, W = blur_B.shape
    kh, kw = k.shape
    fft_shape = opt_fft_size((H + kh - 1, W + kw - 1))
    blur_B_w = wrap_boundary_liu(blur_B, fft_shape)
    inner = blur_B_w[:H, :W]

    # Match the MATLAB blind_deconv_main convention:
    #   Bx = conv2(inner, [-1  1; 0 0], 'valid')   (shape: H-1, W-1)
    #   By = conv2(inner, [-1  0; 1 0], 'valid')
    # We use scipy.signal.convolve2d (which flips kernel) so the same kernels
    # give the same output as MATLAB's conv2.
    dx = np.array([[-1.0, 1.0], [0.0, 0.0]])
    dy = np.array([[-1.0, 0.0], [1.0, 0.0]])
    Bx = convolve2d(inner, dx, mode="valid")
    By = convolve2d(inner, dy, mode="valid")

    S = inner
    for _ in range(opts["xk_iter"]):
        if lambda_ != 0:
            S_full = deblur_tv_pmpr(blur_B_w, k, lambda_, lambda_grad, opts)
            S = S_full[:H, :W]
        else:
            raise NotImplementedError("L0-only fallback path not ported")

        # threshold_pxpy_v1 now returns conv2-valid-shape gradients matching
        # Bx, By (port now uses scipy.signal.convolve2d with the same dx, dy
        # kernels). No alignment hack needed.
        latent_x, latent_y, threshold = threshold_pxpy_v1(S, max(kh, kw), threshold=threshold)
        k = estimate_psf(Bx, By, latent_x, latent_y, lambda_=2.0, psf_size=k.shape)
        k = prune_disconnected(k, threshold=0.1)
        k = np.where(k < 0, 0.0, k)
        ksum = k.sum()
        if ksum > 0:
            k = k / ksum

        lambda_ = max(lambda_ / 1.1, 1e-2)
        lambda_grad = max(lambda_grad / 1.1, 1e-4)

    k = np.where(k < 0, 0.0, k)
    ksum = k.sum()
    if ksum > 0:
        k = k / ksum
    return k, lambda_, lambda_grad, S


def blind_deconv(
    y: np.ndarray,
    lambda_: float = 0.1,
    lambda_grad: float = 5e-3,
    kernel_size: int = 25,
    xk_iter: int = 5,
    k_thresh: int = 20,
    patch_r: int | None = None,
    gamma_correct: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-scale blind deconvolution. Returns (final_kernel, final_interim_latent)."""
    if gamma_correct != 1.0:
        y = np.power(y, gamma_correct)

    ret = RET
    max_itr = max(int(math.floor(math.log(5.0 / kernel_size) / math.log(ret))), 0)
    num_scales = max_itr + 1
    retv = [ret ** i for i in range(num_scales)]
    k1list = [int(math.ceil(kernel_size * r)) for r in retv]
    k1list = [k + (1 if k % 2 == 0 else 0) for k in k1list]

    if patch_r is None:
        r = int(math.floor(0.025 * np.mean(y.shape)))
    else:
        r = patch_r

    opts = dict(xk_iter=xk_iter, r=r, scales=num_scales)

    ks = None
    threshold = None
    S = None
    for s in range(num_scales - 1, -1, -1):
        # MATLAB blind_deconv.m: `for s = num_scales:-1:1` with `opts.s = s` and the
        # kernel initialized at `s == num_scales` (the COARSEST level). So MATLAB
        # opts.s = num_scales is coarsest, opts.s = 1 is finest. Our Python loop runs
        # s = num_scales-1 (coarsest) down to s = 0 (finest), so MATLAB opts.s = s + 1.
        #
        # This matters: deblur_tv_pmpr uses `opts.s < opts.scales/2 -> hard-threshold,
        # else soft-threshold`. Per the paper (Sec III-C), the intended schedule is
        # SOFT (convex l1) at the coarse scales -- to avoid local minima on the
        # nonconvex objective -- then HARD (l0) at the fine scales. With opts.s = s+1,
        # the coarsest level (opts.s = num_scales) takes the soft branch, matching the
        # paper. The previous `num_scales - s` mapping inverted this (hard at coarse),
        # which traps complex/multimodal kernels in local minima.
        opts["s"] = s + 1
        if s == num_scales - 1:
            ks = _init_kernel(k1list[s])
        else:
            ks = _resize_kernel(ks, k1list[s])
        ys = _down_sample(y, retv[s])
        if s == num_scales - 1:
            # MATLAB blind_deconv.m: at the coarsest level, estimate the gradient
            # threshold from the downsampled blurred image (threshold_pxpy_v1 with no
            # threshold arg). This nonzero estimate seeds blind_deconv_main for every
            # scale; passing 0.0 made threshold_pxpy_v1 treat it as "reuse" and never
            # mask gradients (0/1.1 stays 0).
            _, _, threshold = threshold_pxpy_v1(ys, max(ks.shape), threshold=None)
        ks, lambda_, lambda_grad, S = _blind_deconv_main(
            ys, ks, lambda_, lambda_grad, threshold, opts
        )
        ks = adjust_psf_center(ks)
        ks = np.where(ks < 0, 0.0, ks)
        ksum = ks.sum()
        if ksum > 0:
            ks = ks / ksum

    kernel = ks
    if k_thresh > 0:
        cutoff = kernel.max() / k_thresh
        kernel = np.where(kernel < cutoff, 0.0, kernel)
    kernel = kernel / kernel.sum()
    # Final recentering after thresholding -- moves the recovered kernel mass
    # to the geometric center of the array, which matches the convention used
    # by NCC-against-known-PSF gates.
    kernel = adjust_psf_center(kernel)
    if kernel.sum() > 0:
        kernel = kernel / kernel.sum()
    return kernel, S
