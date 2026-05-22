"""Config-driven batch blind deblurring over a folder.

Run:  python -m pmp_deblur.batch config.yaml

The YAML config points at an input folder and sets the blur kernel size (manual —
PMP has no automatic kernel-size estimation) plus the deblurring hyperparameters.
Each image is deblurred and written to the output folder, optionally with a
visualisation of the estimated kernel. Grayscale and RGB inputs are both handled.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from pmp_deblur import deblur

# Defaults for general (non-benchmark) use. The Levin/Kohler benchmarks override
# some of these (e.g. gamma_correct=0.8 and patch_r=5 for Levin).
DEFAULTS = dict(
    lambda_=0.1, lambda_grad=5e-3, lambda_tv=1e-3, lambda_l0=2e-4,
    weight_ring=0, gamma_correct=1.0, xk_iter=5, k_thresh=20, patch_r=None,
)
EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _load_image(path: Path):
    """Return (float64 image in [0,1], is_color). RGB order for color inputs."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    is_color = img.ndim == 3 and img.shape[2] >= 3
    if is_color:
        img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
    elif img.ndim == 3:  # single-channel stored as (H, W, 1)
        img = img[:, :, 0]
    maxval = 65535.0 if img.dtype == np.uint16 else 255.0
    return img.astype(np.float64) / maxval, is_color


def _save_image(path: Path, arr: np.ndarray, is_color: bool):
    u8 = np.round(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    if is_color:
        u8 = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), u8)


def _save_kernel(path: Path, kernel: np.ndarray):
    # Same visualisation as demo_Levin.m: shift to >=0 then scale to [0,1].
    k = kernel - kernel.min()
    m = k.max()
    if m > 0:
        k = k / m
    cv2.imwrite(str(path), np.round(k * 255.0).astype(np.uint8))


def run(config: dict) -> None:
    in_dir = Path(config["input_dir"])
    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    kernel_size = int(config["kernel_size"])
    overrides = {str(k): int(v) for k, v in (config.get("overrides") or {}).items()}
    save_kernel = bool(config.get("save_kernel", True))
    exts = tuple(e.lower() for e in config.get("extensions", EXTENSIONS))
    params = {name: config.get(name, default) for name, default in DEFAULTS.items()}

    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in exts)
    if not files:
        print(f"no images {exts} found in {in_dir}")
        return

    print(f"deblurring {len(files)} image(s): {in_dir} -> {out_dir}")
    ok = 0
    for i, path in enumerate(files, 1):
        ks = overrides.get(path.name, kernel_size)
        t0 = time.time()
        try:
            img, is_color = _load_image(path)
            kernel, latent = deblur(img, kernel_size=ks, **params)
        except Exception as e:  # one bad image must not abort the batch
            print(f"  [{i}/{len(files)}] {path.name}: FAILED ({e})")
            continue
        _save_image(out_dir / f"{path.stem}_deblurred{path.suffix}", latent, is_color)
        if save_kernel:
            _save_kernel(out_dir / f"{path.stem}_kernel.png", kernel)
        ok += 1
        print(f"  [{i}/{len(files)}] {path.name}  ksize={ks}  {time.time() - t0:.1f}s")
    print(f"done: {ok}/{len(files)} succeeded -> {out_dir}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="PMP blind deblurring — batch over a folder via a YAML config"
    )
    ap.add_argument("config", help="path to the YAML config file")
    args = ap.parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    run(config)


if __name__ == "__main__":
    main()
