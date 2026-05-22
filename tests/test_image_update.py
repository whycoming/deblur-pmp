import numpy as np
import pytest
from pmp_deblur.core.image_update import deblur_tv_pmpr
from tests.conftest import synth_blur


def _psnr(x, y, peak=1.0):
    mse = float(np.mean((x - y) ** 2))
    if mse == 0:
        return float("inf")
    return 10 * np.log10(peak ** 2 / mse)


def test_signature_and_shape(cameraman_gray, known_motion_psf):
    blurred = synth_blur(cameraman_gray, known_motion_psf)
    H, W = blurred.shape
    opts = dict(s=1, scales=4, r=int(0.025 * np.mean(blurred.shape)))
    S = deblur_tv_pmpr(blurred, known_motion_psf, lambda_=0.0, mu=4e-3, opts=opts)
    assert S.shape == blurred.shape


def test_known_kernel_recovers_image(cameraman_gray, known_motion_psf):
    """Operator-layer P2 gate: known kernel -> PSNR >= 28 dB on cameraman.

    Forward blur uses synth_blur (wrap-pad), which produces a perfectly H x W-periodic
    blurred image. The deblurrer assumes circular convolution at the input's shape,
    so we pass blurred directly without extra wrap_boundary_liu -- adding it would
    destroy periodicity and tank the gate. The 28 dB threshold (vs. ~29 dB observed
    at mu=1e-4) has small headroom for numerical noise. mu=1e-4 is below the original
    4e-3 because here there is no observation noise; an over-strong L0 prior would
    over-smooth true gradients.
    """
    blurred = synth_blur(cameraman_gray, known_motion_psf).clip(0, 1)
    H, W = blurred.shape
    opts = dict(s=1, scales=4, r=int(0.025 * np.mean(blurred.shape)))
    S = deblur_tv_pmpr(blurred, known_motion_psf, lambda_=0.0, mu=1e-4, opts=opts)
    recovered = S[:H, :W].clip(0, 1)
    psnr = _psnr(recovered, cameraman_gray)
    assert psnr >= 28.0, f"PSNR {psnr:.2f} < 28 dB"
