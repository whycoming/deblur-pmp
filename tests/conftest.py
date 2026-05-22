"""Shared test fixtures for pmp_deblur."""
import numpy as np
import pytest


@pytest.fixture
def cameraman_gray():
    """Returns the classic 512x512 cameraman test image, float64 in [0,1]."""
    from skimage import data, img_as_float
    return img_as_float(data.camera()).astype(np.float64)


@pytest.fixture
def cameraman_rgb(cameraman_gray):
    """Returns cameraman replicated to a (512, 512, 3) RGB image."""
    return np.stack([cameraman_gray] * 3, axis=-1)


@pytest.fixture
def known_motion_psf():
    """Returns a deterministic 21x21 diagonal motion blur kernel, sum=1."""
    psf = np.zeros((21, 21), dtype=np.float64)
    coords = np.linspace(3, 17, 15)
    for x, y in zip(coords, coords):
        xi, yi = int(round(x)), int(round(y))
        psf[yi, xi] += 1.0
    psf /= psf.sum()
    return psf


def synth_blur(image, kernel):
    """Forward-blur a grayscale or RGB image with a 2D kernel (no noise).

    Uses ``wrap`` boundary handling (manual circular pad + fftconvolve, then crop)
    to match the periodicity assumed by FFT-based deconvolution. Downstream PSNR
    gates assume this boundary mode; do not change to zero-pad or reflect without
    also revisiting the gate thresholds.
    """
    from scipy.signal import fftconvolve
    pad = max(kernel.shape) // 2
    if image.ndim == 2:
        padded = np.pad(image, pad, mode="wrap")
        out = fftconvolve(padded, kernel, mode="same")
        return out[pad:pad + image.shape[0], pad:pad + image.shape[1]]
    else:
        result = np.empty_like(image)
        for c in range(image.shape[-1]):
            padded = np.pad(image[..., c], pad, mode="wrap")
            out = fftconvolve(padded, kernel, mode="same")
            result[..., c] = out[pad:pad + image.shape[0], pad:pad + image.shape[1]]
        return result


# ============================================================================
# Benchmark dataset fetch (for tests/test_benchmarks.py only)
# ============================================================================

import cv2
import os
import subprocess
from pathlib import Path

REPO_URL = "https://github.com/FWen/deblur-pmp.git"
DATA_DIR = Path(__file__).parent / "data" / "deblur-pmp"


@pytest.fixture(scope="session")
def reference_data():
    """Sparse-clones the FWen/deblur-pmp repo to access Levin_data/ and BlurryImages/."""
    if not DATA_DIR.exists():
        DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "git", "clone", "--depth", "1", REPO_URL, str(DATA_DIR)
        ], check=True)
    return DATA_DIR


def load_levin_image(data_dir: Path, img_idx: int, ker_idx: int):
    """Load one of the 32 (4 imgs x 8 kernels) Levin .mat samples."""
    from scipy.io import loadmat
    mat_path = data_dir / "Levin_data" / f"im0{img_idx}_ker0{ker_idx}.mat"
    if not mat_path.exists():
        raise FileNotFoundError(mat_path)
    d = loadmat(str(mat_path))
    return d["y"].astype(np.float64), d["x"].astype(np.float64), d["f"].astype(np.float64)


def load_kohler_image(data_dir: Path, img_idx: int, blur_idx: int):
    """Load one of the 48 (4 imgs x 12 kernels) Kohler PNG samples."""
    blur_path = data_dir / "BlurryImages" / f"Blurry{img_idx}_{blur_idx}.png"
    img = cv2.imread(str(blur_path))
    if img is None:
        raise FileNotFoundError(blur_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    return img
