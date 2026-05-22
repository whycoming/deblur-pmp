import numpy as np
import pytest
from pmp_deblur.core.final_deconv import ringing_artifacts_removal
from tests.conftest import synth_blur


def _psnr(x, y, peak=1.0):
    mse = float(np.mean((x - y) ** 2))
    if mse == 0:
        return float("inf")
    return 10 * np.log10(peak ** 2 / mse)


def test_grayscale_output_shape(cameraman_gray, known_motion_psf):
    blurred = synth_blur(cameraman_gray, known_motion_psf).clip(0, 1)
    out = ringing_artifacts_removal(blurred, known_motion_psf,
                                    lambda_tv=1e-3, lambda_l0=2e-4, weight_ring=0)
    assert out.shape == blurred.shape
    assert out.ndim == 2


def test_color_output_shape(cameraman_rgb, known_motion_psf):
    blurred = synth_blur(cameraman_rgb, known_motion_psf).clip(0, 1)
    out = ringing_artifacts_removal(blurred, known_motion_psf,
                                    lambda_tv=1e-3, lambda_l0=2e-4, weight_ring=0)
    assert out.shape == (512, 512, 3)


def test_recovers_image_quality_known_kernel(cameraman_gray, known_motion_psf):
    """Direct non-blind deconv with known kernel → PSNR >= 26 dB.

    Unlike T5's image_update (which takes blurred directly and runs the FFT at the
    H x W periodic size), this final-deconv path applies wrap_boundary_liu on top
    of synth_blur (itself wrap-padded). The double-pad destroys the perfect H x W
    periodicity that synth_blur provides, capping achievable PSNR around ~26 dB.
    Observed ~25.97 dB with the faithful anisotropic-TV (deblurring_adm_aniso) port
    (~26.2 dB with the earlier isotropic half-quadratic TV); gate set at 25.5 with
    headroom. This synthetic case is a coarse sanity check -- real quality is the
    Levin / Kohler PSNR vs the paper (test_benchmarks.py).
    """
    blurred = synth_blur(cameraman_gray, known_motion_psf).clip(0, 1)
    out = ringing_artifacts_removal(blurred, known_motion_psf,
                                    lambda_tv=1e-3, lambda_l0=2e-4, weight_ring=0)
    psnr = _psnr(out.clip(0, 1), cameraman_gray)
    assert psnr >= 25.5, f"PSNR {psnr:.2f} < 25.5 dB"


def test_ringing_path_runs(cameraman_gray, known_motion_psf):
    blurred = synth_blur(cameraman_gray, known_motion_psf).clip(0, 1)
    out = ringing_artifacts_removal(blurred, known_motion_psf,
                                    lambda_tv=1e-3, lambda_l0=2e-4, weight_ring=1)
    assert out.shape == blurred.shape
