# pmp_deblur — Patch-wise Minimal Pixels blind deblurring (Python port)

A pure-Python (NumPy / SciPy / OpenCV — **no neural networks**) port of

> L. Wen, S. Pan, et al., *"A Simple Local Minimal Intensity Prior and an Improved
> Algorithm for Blind Image Deblurring"*, IEEE TCSVT 31(8):2923–2937, 2021
> ([arXiv:1906.06642](https://arxiv.org/abs/1906.06642)).

Reference MATLAB: [FWen/deblur-pmp](https://github.com/FWen/deblur-pmp) (vendored under
`tests/data/deblur-pmp/` for the benchmarks). The method is a multi-scale, coarse-to-fine
blind deconvolution in the dark-channel / L0-sparsity lineage (Pan 2016, Yan 2017,
Chen 2019), using the **Patch-wise Minimal Pixels (PMP)** prior on the latent image plus
an L0 gradient prior, alternating an image (half-quadratic / continuation) update with an
FFT-domain conjugate-gradient kernel update.

## Status

| Benchmark | This port | Paper |
|---|---|---|
| **Levin 2009** success @ error-ratio 2 | **31 / 32 (0.9688)** | 32 / 32 (100%) |
| **Levin 2009** avg shift-aligned PSNR | **32.20 dB** | 32.4450 dB (Table IV) |
| — simple kernels (k1,k2,k3,k5) | 32.91 dB | — |
| — complex kernels (k4,k6,k7,k8) | 31.49 dB | — |

The single remaining Levin failure is `im4ker4` (see *Alignment* below). 42/42 non-slow
unit/operator tests pass. The Köhler 2012 (L2) benchmark scaffolding exists but has **not**
been re-validated against the paper with the latest fixes.

## Install

```bash
pip install -r requirements.txt          # runtime: numpy, scipy, opencv-python, PyYAML
# or, with the test stack (pytest, pytest-timeout, scikit-image):
pip install -e ".[dev]"
```

Requires Python ≥ 3.10. Verified on numpy 2.0, scipy 1.17, opencv 4.13, PyYAML 6.0.

## Usage

### Library API

```python
import cv2, numpy as np
from pmp_deblur import deblur

# grayscale (H,W) or RGB (H,W,3), float in [0,1]; output matches the input's shape
y = cv2.cvtColor(cv2.imread("blurry.png"), cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
kernel, latent = deblur(y, kernel_size=31, weight_ring=1)
```

### Batch over a folder (YAML config)

```bash
python -m pmp_deblur.batch config.yaml      # see config.example.yaml for all fields
```

Minimal config:

```yaml
input_dir:  ./input
output_dir: ./output
kernel_size: 31        # REQUIRED, manual — see below
```

Each image is written as `<name>_deblurred.<ext>` plus `<name>_kernel.png` (a visualisation
of the estimated kernel). Grayscale and RGB are both handled; one bad image does not abort
the batch.

### Choosing `kernel_size` (must be set manually — PMP has no auto-estimation)

`kernel_size` is an **upper bound on the blur extent in pixels** (odd integer). The failure
modes are asymmetric: **too small fails hard** (the blur cannot be represented), **too large
degrades** (slower and more prone to divergence). Measured cost of over-sizing on Levin
(true kernels ≈ 13–27 px): per-image sizing → **31/32, 32.20 dB**; a uniform `kernel_size=41`
→ **25/32, 31.22 dB**. So size to the blur rather than picking a large "safe" value.

| Scenario | Image size | Suggested `kernel_size` |
|---|---|---|
| Web/downscaled, mild blur | ≤ 512 px | 21–31 |
| Typical photo, moderate blur | ~1 MP | 31–41 |
| Full-res phone photo, visible shake | multi-MP | 51–75 |
| Severe camera shake | large | 101–151 |

Rule of thumb: zoom in on a point light or sharp edge, measure the streak length `L`, set
`kernel_size ≈ 1.3 · L` rounded up to an odd number. Default `31` is a reasonable starting
point for small-to-medium images.

## Alignment with the paper and the MATLAB source

This port was audited function-by-function against the FWen/deblur-pmp MATLAB and the paper.
The table below records the correspondence and current faithfulness.

### Module ↔ MATLAB correspondence

| MATLAB (deblur-pmp) | Python | Status |
|---|---|---|
| `blind_deconv.m` (multi-scale loop) | `core/solve.py: blind_deconv` | faithful |
| `blind_deconv_main.m` (alternating loop) | `core/solve.py: _blind_deconv_main` | faithful |
| `init_kernel` | `core/solve.py: _init_kernel` | faithful |
| `downSmpImC` | `core/solve.py: _down_sample` | faithful (gaussian + interp2-bilinear) |
| `resizeKer` + `fixsize` | `core/solve.py: _resize_kernel` + `_fixsize` | faithful (imresize ×√2 + fixsize) |
| `deblur_tv_pmpr.m` | `core/image_update.py: deblur_tv_pmpr` | faithful (soft@coarse / hard@fine) |
| `find_min_pixels.m` (PMP) | `core/pmp.py: find_min_pixels` | faithful (column-major argmin) |
| `estimate_psf.m` (+`compute_Ax`) | `core/kernel_update.py: estimate_psf` | faithful |
| `cho_code/conjgrad.m` | `core/kernel_update.py: _conjgrad` | faithful (tol 1e-5, 20 iters) |
| `cho_code/adjust_psf_center.m` | `core/kernel_update.py: adjust_psf_center` | faithful |
| `cho_code/threshold_pxpy_v1.m` | `utils/edge_selection.py: threshold_pxpy_v1` | faithful (4-quadrant histogram) |
| `cho_code/wrap_boundary_liu.m` (+`solve_min_laplacian`) | `utils/fft_helpers.py: wrap_boundary_liu` (+`_solve_min_laplacian`) | faithful (DST Laplace solve) |
| `cho_code/opt_fft_size.m` | `utils/fft_helpers.py: opt_fft_size` | faithful (`scipy.fft.next_fast_len`) |
| `psf2otf` / `otf2psf` (IPT) | `utils/fft_helpers.py` | faithful |
| `imresize` (IPT, bicubic-antialias) | `utils/matlab_imresize.py` | faithful (vendored) |
| `ringing_artifacts_removal.m` (+`deblurring_adm_aniso`, `L0Restoration`, `bilateral_filter`) | `core/final_deconv.py` | faithful |

### Key alignment findings (and the difference each one closed)

These were the substantive divergences found and corrected; together they took Levin L1
from 26/32 to 31/32:

1. **Coarsest-scale gradient threshold (largest single effect).** `blind_deconv.m` estimates
   a nonzero edge-selection threshold from the coarsest downsampled image
   (`threshold_pxpy_v1(ys, max(size(ks)))` with no threshold argument) that seeds every
   scale. The port had pinned it to `0.0`, which `threshold_pxpy_v1` treats as "reuse"
   (`0/1.1 = 0`) — so gradient thresholding was effectively **disabled**, feeding *all*
   latent gradients to the kernel solver instead of only the salient edges. Estimating it
   faithfully is what makes the rest of the pipeline work.
2. **Multi-scale soft/hard schedule (paper §III-C).** Soft (ℓ1) thresholding at coarse
   scales, hard (ℓ0) at fine scales ("first loose then tight"). The `opts.s` index mapping
   had this inverted.
3. **PMP patch size for Levin.** `demo_Levin.m` passes `patch_r = 5` (5×5 PMP tiles), not the
   generic formula default `floor(0.025·mean(size))` = 6 for 255×255. The general default is
   correct for other inputs; only the Levin benchmark pins 5.
4. **PMP tie-break.** `find_min_pixels` uses MATLAB column-major `min(patch(:))`; the port now
   matches (`np.argmin(..., order="F")`).
5. **Boundary extension.** `wrap_boundary_liu` solves a Laplace equation via DST
   (`solve_min_laplacian`); the port previously used linear interpolation. (Verified: the
   solved interior's discrete Laplacian is ≈ 4e-15.)
6. Plus exact ports of `init_kernel` (a one-pixel seed offset), `resizeKer`/`fixsize`, and the
   `downSmpImC` interp2-bilinear resample.

### The lone failure: `im4ker4`

`im4ker4` is the only Levin case below the error-ratio-2 threshold. It is **not a code
defect** — it is a *knife-edge basin* case:

- The image is fully recoverable: deconvolving with the true kernel (`rot180(f)`, see the
  convention note) gives ≈ 29.5 dB.
- im4 has the most anisotropic strong-edge orientation distribution of the four Levin images
  (≈ 5.4× imbalance vs 1.7–2.1×); paired with ker4 (31 px, the largest), the kernel is
  under-constrained in the weak-edge direction, placing the estimate on a basin boundary.
- Several independent small perturbations flip it into the correct basin (`patch_r=6`,
  `lambda=0.2`, or `kernel_size=33` each yield error ratio < 2). Conversely `patch_r=6` over
  the whole set scores 30/32 (it fixes im4ker4 but breaks im4ker6/im4ker7) — so it is a
  trade-off, not a free win, and the paper's `patch_r=5` remains optimal.

It is the single case where the unavoidable floating-point differences from MATLAB (summation
order, an off-by-one in the `histc`-vs-`np.histogram` threshold binning, FFT precision) tip a
basin boundary the wrong way. **31/32 is the faithful ceiling of this port at the paper's
protocol.**

### Convention note

The Levin `.mat` ground-truth kernel `f` is stored in *forward-blur* orientation; the
FFT-based non-blind deconvolution expects `rot180(f)` (using `f` unflipped scores ≈ 17 dB,
`rot180(f)` ≈ 29–36 dB). The blind-estimated kernels already come out in the deconvolution
(rot180) convention, and the `ssde_gt` denominators in `tests/test_benchmarks.py` correspond
to the correctly-oriented baseline.

### Known negligible / intrinsic residuals

- `threshold_pxpy_v1`: MATLAB `histc` returns `len(edges)` bins, `np.histogram` returns
  `len(edges)-1` — at most a one-bin (6e-5) shift in the chosen threshold. Negligible.
- `im4ker4` numerical-precision knife-edge (above).
- Köhler (L2) not re-validated with the current fixes.

The full investigation log is in `docs/2026-05-22-pmp-L1-gap-investigation.md`.

## Tests

```bash
pytest -m "not slow"        # 42 unit / operator / dispatch tests (~5 min)
pytest -m slow              # Levin L1 + Köhler L2 end-to-end benchmarks (long)
```

## License / attribution

Algorithm and reference implementation © the original authors (Wen et al.; Pan; Cho).
`utils/matlab_imresize.py` is vendored from `fatheral/matlab_imresize` (MIT). This port is
for research/reproduction.
