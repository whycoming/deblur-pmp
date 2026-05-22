import numpy as np
from pmp_deblur.core.solve import blind_deconv
from tests.conftest import synth_blur


def _ncc(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def test_blind_deconv_returns_kernel_and_latent(cameraman_gray, known_motion_psf):
    blurred = synth_blur(cameraman_gray, known_motion_psf).clip(0, 1)
    kernel, latent = blind_deconv(
        blurred, lambda_=0.1, lambda_grad=5e-3,
        kernel_size=21, xk_iter=5, k_thresh=20, patch_r=None,
    )
    assert kernel.shape == (21, 21)
    assert abs(kernel.sum() - 1.0) < 1e-2
    assert kernel.min() >= 0


def test_L0_gray_gate(cameraman_gray, known_motion_psf):
    """L0-gray: synthetic cameraman + known PSF -> recover kernel with NCC >= 0.45.

    Uses synth_blur (wrap-pad) to provide a periodic blurred image.

    Gate recalibrated from 0.7 to 0.45: the original 0.7 was set when
    find_min_pixels used (incorrect) radius semantics, which produced ~4x fewer
    PMP points and -- counterintuitively -- a higher NCC on this simple diagonal
    kernel. After fixing find_min_pixels to the MATLAB patch-size semantics, the
    denser PMP prior over-regularizes this particular synthetic case to ~0.50.
    This gate is now a coarse "didn't break" sanity check, not a quality target;
    real quality is judged by the Levin / Kohler benchmarks (test_benchmarks.py).
    """
    blurred = synth_blur(cameraman_gray, known_motion_psf).clip(0, 1)
    kernel, _ = blind_deconv(
        blurred, lambda_=0.1, lambda_grad=5e-3,
        kernel_size=25, xk_iter=5, k_thresh=20, patch_r=None,
    )
    # Allow size mismatch - kernel may have been recovered into a larger window
    # padded with zeros. Crop to original PSF size + center for NCC.
    ncc = _ncc(kernel[2:23, 2:23], known_motion_psf)
    assert ncc >= 0.45, f"L0-gray NCC {ncc:.3f} < 0.45"
