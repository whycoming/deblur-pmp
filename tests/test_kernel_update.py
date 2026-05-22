import numpy as np
from pmp_deblur.core.kernel_update import estimate_psf, adjust_psf_center, prune_disconnected
from tests.conftest import synth_blur


def _ncc(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / max(denom, 1e-12))


def test_estimate_psf_known_image_recovers_kernel(cameraman_gray, known_motion_psf):
    """Operator P3: given clean cameraman gradients + blurred cameraman gradients
    (forward-blurred via synth_blur which uses wrap-pad), estimate_psf should
    recover known_motion_psf with NCC >= 0.9.
    """
    blurred = synth_blur(cameraman_gray, known_motion_psf)
    Bx = np.diff(blurred, axis=1, append=blurred[:, :1])
    By = np.diff(blurred, axis=0, append=blurred[:1, :])
    Lx = np.diff(cameraman_gray, axis=1, append=cameraman_gray[:, :1])
    Ly = np.diff(cameraman_gray, axis=0, append=cameraman_gray[:1, :])
    k_est = estimate_psf(Bx, By, Lx, Ly, lambda_=2.0, psf_size=known_motion_psf.shape)
    assert k_est.shape == known_motion_psf.shape
    assert abs(k_est.sum() - 1.0) < 1e-2
    ncc = _ncc(k_est, known_motion_psf)
    assert ncc >= 0.9, f"NCC {ncc:.3f} < 0.9"


def test_adjust_psf_center_centers_mass():
    k = np.zeros((11, 11))
    k[2, 3] = 1.0
    k_centered = adjust_psf_center(k)
    # Centered: peak should be near the middle (5, 5)
    yc, xc = np.unravel_index(int(np.argmax(k_centered)), k_centered.shape)
    assert abs(yc - 5) <= 1 and abs(xc - 5) <= 1


def test_prune_disconnected_removes_small_blobs():
    k = np.zeros((11, 11))
    k[5, 4:7] = 0.3              # main blob, total mass 0.9
    k[0, 0] = 0.05               # tiny isolated blob, mass 0.05
    k = k / k.sum()
    k_pruned = prune_disconnected(k, threshold=0.1)
    assert k_pruned[0, 0] == 0
    assert k_pruned[5, 5] > 0
