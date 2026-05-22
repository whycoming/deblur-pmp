"""End-to-end benchmark gates (L1 Levin, L2 Köhler). Marked slow."""
import numpy as np
import pytest
from pathlib import Path
from pmp_deblur import deblur

# === PAPER-REPORTED TARGET VALUES ===
# Source: Wen et al. 2021 TCSVT 31(8):2923-2937, arXiv:1906.06642v5.
# Transcribed 2026-05-21 with HIGH confidence:
# - Levin: paper text Section V states "100% success at an error ratio of 2"
# - Köhler: Table III row "Ours" PSNR = 29.9764 dB

LEVIN_SUCCESS_RATE_AT_ERROR_2 = 1.00   # 100% per paper text Section V
KOHLER_MEAN_PSNR_DB = 29.9764           # paper Table III "Ours" row


@pytest.mark.slow
@pytest.mark.timeout(7200)
def test_L1_levin_success_rate(reference_data):
    """L1 gate: error-ratio-2 success rate >= (paper number) - 5 pp on Levin 2009."""
    if LEVIN_SUCCESS_RATE_AT_ERROR_2 is None:
        pytest.skip("LEVIN_SUCCESS_RATE_AT_ERROR_2 not yet transcribed from paper (see module docstring)")

    from tests.conftest import load_levin_image
    kernel_sizes = [25, 25, 25, 31, 25, 25, 25, 25]
    ssde = np.zeros((4, 8))
    for img_idx in range(1, 5):
        for ker_idx in range(1, 9):
            y, x_gt, k_gt = load_levin_image(reference_data, img_idx, ker_idx)
            kernel, latent = deblur(
                y, kernel_size=kernel_sizes[ker_idx - 1],
                lambda_=0.1, lambda_grad=5e-3,
                lambda_tv=1e-3, lambda_l0=2e-4,
                weight_ring=(1 if ker_idx in (4, 8) else 0),
                gamma_correct=0.8, xk_iter=6,
                patch_r=5,  # demo_Levin.m explicitly passes patch_r=5; the default
                            # formula floor(0.025*mean(size))=6 for 255x255 starves PMP
            )
            ssde[img_idx - 1, ker_idx - 1] = _comp_upto_shift(latent.clip(0, 1), x_gt)
    ssde_gt = np.array([
        [33.2452, 37.8673, 26.1407, 48.3362, 21.0029, 15.8103, 20.6043, 26.1233],
        [48.3678, 51.6701, 42.9596, 72.8446, 27.9074, 20.3612, 39.6822, 40.9937],
        [31.8456, 36.5485, 18.6523, 39.4669, 14.8198, 10.0371, 13.1905, 23.4166],
        [30.0886, 44.1580, 15.3129, 39.8219, 15.4713, 17.9402, 14.8388, 23.1270],
    ])
    err_ratio = ssde / ssde_gt
    success_at_2 = float((err_ratio <= 2.0).mean())
    print(f"L1 observed success@2 = {success_at_2:.4f}", flush=True)
    assert success_at_2 >= LEVIN_SUCCESS_RATE_AT_ERROR_2 - 0.05, (
        f"L1 fail: success@2 = {success_at_2:.3f}, "
        f"target {LEVIN_SUCCESS_RATE_AT_ERROR_2:.3f} - 0.05 pp"
    )


@pytest.mark.slow
@pytest.mark.timeout(14400)
def test_L2_kohler_mean_psnr(reference_data):
    """L2 gate: mean PSNR >= (paper number) - 0.5 dB on Köhler 2012."""
    if KOHLER_MEAN_PSNR_DB is None:
        pytest.skip("KOHLER_MEAN_PSNR_DB not yet transcribed from paper (see module docstring)")

    from tests.conftest import load_kohler_image
    psnrs = []
    kernel_sizes = [
        [41, 41, 41, 41, 41, 41, 41, 121, 125, 151, 75, 41],
        [41, 41, 41, 41, 41, 41, 41, 121, 125, 151, 75, 41],
        [41, 41, 31, 21, 41, 41, 41, 121, 101, 151, 75, 41],
        [41, 41, 31, 21, 41, 41, 41, 121, 101, 151, 75, 41],
    ]
    for img_idx in range(1, 5):
        for blur_idx in range(1, 13):
            y = load_kohler_image(reference_data, img_idx, blur_idx)
            wr = 1 if (blur_idx == 8 or (blur_idx == 10 and img_idx == 2) or blur_idx == 11) else 0
            ll0 = 2e-4 if wr else 1e-3
            kernel, latent = deblur(
                y, kernel_size=kernel_sizes[img_idx - 1][blur_idx - 1],
                lambda_=0.1, lambda_grad=4e-3,
                lambda_tv=1e-3, lambda_l0=ll0,
                weight_ring=wr, gamma_correct=1.0, xk_iter=5,
            )
            gt_path = reference_data / "GroundTruthImg" / f"GroundTruth{img_idx}_1.png"
            if not gt_path.exists():
                continue
            import cv2 as _cv2
            gt = _cv2.cvtColor(_cv2.imread(str(gt_path)), _cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
            mse = float(np.mean((latent.clip(0, 1) - gt) ** 2))
            psnrs.append(10 * np.log10(1.0 / max(mse, 1e-12)))
    mean_psnr = float(np.mean(psnrs))
    print(f"L2 observed mean PSNR = {mean_psnr:.4f} dB (n={len(psnrs)})", flush=True)
    assert mean_psnr >= KOHLER_MEAN_PSNR_DB - 0.5, (
        f"L2 fail: mean PSNR {mean_psnr:.2f} dB, target {KOHLER_MEAN_PSNR_DB:.2f} - 0.5 dB"
    )


def _comp_upto_shift(I1, I2, max_shift=5, step=0.25):
    """Port of Anat Levin's comp_upto_shift.m (deblur-pmp/comp_upto_shift.m).

    Crops I2 to interior [15:-15, 15:-15]; crops I1 to interior plus a
    `max_shift` buffer; then searches over a 41x41 grid of sub-pixel
    shifts in [-5, +5] (step 0.25) with bilinear interpolation, returning
    the minimum SSE.
    """
    from scipy.ndimage import map_coordinates
    crop = 15 - max_shift  # 10 when max_shift=5
    I2c = I2[15:-15, 15:-15]
    I1c = I1[crop:-crop, crop:-crop]
    N1, N2 = I2c.shape
    shifts = np.linspace(-max_shift, max_shift, int(2 * max_shift / step) + 1)
    gy0, gx0 = np.meshgrid(np.arange(N1), np.arange(N2), indexing="ij")
    gy0 = gy0.astype(float)
    gx0 = gx0.astype(float)
    best = float("inf")
    for sy in shifts:
        for sx in shifts:
            # MATLAB I1 axes run 1-max_shift..N+max_shift in 1-indexed coords;
            # Python I1c[0,0] corresponds to MATLAB (1-max_shift, 1-max_shift).
            # So query MATLAB coord (gy0_py+1+sy, gx0_py+1+sx) → Python index
            # (gy0_py + sy + max_shift, gx0_py + sx + max_shift).
            y_idx = gy0 + sy + max_shift
            x_idx = gx0 + sx + max_shift
            tI1 = map_coordinates(I1c, [y_idx, x_idx], order=1, mode="nearest")
            ssde = float(np.sum((tI1 - I2c) ** 2))
            if ssde < best:
                best = ssde
    return best


def test_comp_upto_shift_sanity():
    """The bilinear-interp version should give SSE ≈ 0 when I1 ≡ I2 with no shift.
    With a small constant offset the SSE should grow predictably."""
    rng = np.random.RandomState(0)
    img = rng.rand(64, 64)
    ssde_same = _comp_upto_shift(img.copy(), img.copy())
    # Self-match: best shift is (0,0), ssde should be ~0 (numerical noise only)
    assert ssde_same < 1e-6, f"Self-match SSE should be ~0, got {ssde_same}"
    # Translating I2 by 0.5 pixels should NOT cause large SSE (sub-pixel search finds it)
    from scipy.ndimage import shift as ndi_shift
    img_shifted = ndi_shift(img, shift=(0.5, 0.5), order=1, mode="nearest")
    ssde_shifted = _comp_upto_shift(img.copy(), img_shifted)
    # With 0.25-step search, 0.5 should be exactly hit; SSE should be small
    assert ssde_shifted < 1.0, f"0.5-pixel shift SSE should be small, got {ssde_shifted}"
