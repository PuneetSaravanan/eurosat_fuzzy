# src/features/rgb_indices.py
"""
RGB-derived indices and simple color features for EuroSAT-like imagery.

This file provides:
- NDVI-like (from RGB): ndvi_gr, ndvi_rb
- NDWI-like (from RGB): ndwi_gb
- VARI (Visible Atmospherically Resistant Index)
- ExG (Excess Green), CIVE (Color Index of Vegetation Extraction)
- Brightness (HSV-V), Saturation (HSV-S)
- Colorfulness (Hasler & Süsstrunk), Colorfulness per pixel mean
- Per-channel means/stds
- Global aggregations (mean, std, 25/50/75 percentiles for each index)

It can also be used as a CLI to batch-process a directory of images and
output a CSV of features:

Example:
    python -m src.features.rgb_indices \\
        --input_dir data/raw/EuroSAT_RGB \\
        --output_csv data/interim/rgb_features.csv \\
        --image_size 64 \\
        --workers 0
"""

import argparse
import math
import os
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
from PIL import Image
import pandas as pd
from tqdm import tqdm


# -------------------------
# Core utilities
# -------------------------

_EPS = 1e-6
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _to_float_rgb(arr: np.ndarray) -> np.ndarray:
    """
    Ensure HxWxC float32 in [0,1], RGB order.
    Accepts uint8 or float arrays; if single-channel, tile to 3.
    """
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
        # If inputs are 0-255 floats, scale down
        if arr.max() > 1.5:
            arr = arr / 255.0
    # If grayscale mistakenly expanded with C!=3, fix
    if arr.shape[-1] == 4:  # RGBA -> RGB
        arr = arr[..., :3]
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected 3 channels, got {arr.shape}")
    return np.clip(arr, 0.0, 1.0)


def _percentiles(x: np.ndarray, qs=(25, 50, 75)) -> Tuple[float, ...]:
    return tuple(np.percentile(x, q) if np.isfinite(x).any() else 0.0 for q in qs)


# -------------------------
# Indices (per-pixel)
# -------------------------

def ndvi_gr(rgb: np.ndarray) -> np.ndarray:
    """
    NDVI-like from RGB using Green and Red:
    (G - R) / (G + R)
    Higher -> more vegetation-like.
    """
    r = rgb[..., 0]
    g = rgb[..., 1]
    return (g - r) / (g + r + _EPS)


def ndvi_rb(rgb: np.ndarray) -> np.ndarray:
    """
    NDVI-like from RGB using Red and Blue:
    (R - B) / (R + B)
    Useful complementary vegetation proxy.
    """
    r = rgb[..., 0]
    b = rgb[..., 2]
    return (r - b) / (r + b + _EPS)


def ndwi_gb(rgb: np.ndarray) -> np.ndarray:
    """
    NDWI-like from RGB using Green and Blue:
    (G - B) / (G + B)
    Higher -> more water-like (heuristic proxy).
    """
    g = rgb[..., 1]
    b = rgb[..., 2]
    return (g - b) / (g + b + _EPS)

def ndwi_bg(rgb: np.ndarray) -> np.ndarray:
    g = rgb[..., 1]; b = rgb[..., 2]
    return (b - g) / (b + g + _EPS)

def vari(rgb: np.ndarray) -> np.ndarray:
    """
    Visible Atmospherically Resistant Index:
    (G - R) / (G + R - B)
    """
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    return (g - r) / (g + r - b + _EPS)


def exg(rgb: np.ndarray) -> np.ndarray:
    """
    Excess Green (scaled):
    ExG = 2*G - R - B  (then normalized to [-1,1] by dividing by 2)
    """
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    exg_raw = 2.0 * g - r - b
    # Normalize to approximately [-1,1] range for stability
    return exg_raw / 2.0


def cive(rgb: np.ndarray) -> np.ndarray:
    """
    Color Index of Vegetation Extraction (common form):
    CIVE = 0.441*R - 0.811*G + 0.385*B + 18.78745
    We re-scale roughly to [-1,1] using a heuristic divisor.
    """
    r = rgb[..., 0] * 255.0
    g = rgb[..., 1] * 255.0
    b = rgb[..., 2] * 255.0
    idx = 0.441 * r - 0.811 * g + 0.385 * b + 18.78745
    # Heuristic normalization
    return idx / 255.0


def hsv_features(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert to HSV and return H, S, V in [0,1].
    """
    import colorsys
    h = np.zeros(rgb.shape[:2], dtype=np.float32)
    s = np.zeros_like(h)
    v = np.zeros_like(h)
    # Vectorized colorsys is not available; do a fast loop over rows
    flat = rgb.reshape(-1, 3)
    hv = np.zeros((flat.shape[0], 3), dtype=np.float32)
    for i in range(flat.shape[0]):
        r, g, b = flat[i]
        hh, ss, vv = colorsys.rgb_to_hsv(float(r), float(g), float(b))
        hv[i, 0] = hh
        hv[i, 1] = ss
        hv[i, 2] = vv
    hv = hv.reshape(rgb.shape[0], rgb.shape[1], 3)
    h, s, v = hv[..., 0], hv[..., 1], hv[..., 2]
    return h, s, v


def colorfulness(rgb: np.ndarray) -> np.ndarray:
    """
    Per Hasler & Süsstrunk measure (per-image scalar usually).
    Here we compute per-pixel colorfulness using local rg/yb vectors:
      rg = R - G
      yb = 0.5*(R + G) - B
    Per-pixel colorfulness = sqrt(std_rg^2 + std_yb^2) + 0.3*sqrt(mean_rg^2 + mean_yb^2)
    We approximate per-pixel version by using absolute values (|rg|, |yb|).
    """
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    # Local proxy: magnitude of chroma vector
    return np.sqrt(rg ** 2 + yb ** 2)


def image_colorfulness_scalar(rgb: np.ndarray) -> float:
    """
    Standard scalar colorfulness for the entire image (Hasler & Süsstrunk).
    """
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std_rg = np.std(rg)
    std_yb = np.std(yb)
    mean_rg = np.mean(np.abs(rg))
    mean_yb = np.mean(np.abs(yb))
    return float(np.sqrt(std_rg ** 2 + std_yb ** 2) + 0.3 * np.sqrt(mean_rg ** 2 + mean_yb ** 2))


# -------------------------
# Aggregation (per-image)
# -------------------------

def aggregate_map_stats(name: str, m: np.ndarray) -> Dict[str, float]:
    m = m.astype(np.float32)
    m = m[np.isfinite(m)]
    if m.size == 0:
        return {
            f"{name}_mean": 0.0,
            f"{name}_std": 0.0,
            f"{name}_p25": 0.0,
            f"{name}_p50": 0.0,
            f"{name}_p75": 0.0,
        }
    p25, p50, p75 = _percentiles(m, (25, 50, 75))
    return {
        f"{name}_mean": float(np.mean(m)),
        f"{name}_std": float(np.std(m)),
        f"{name}_p25": float(p25),
        f"{name}_p50": float(p50),
        f"{name}_p75": float(p75),
    }


def extract_rgb_indices_features(img: Image.Image, image_size: int = 64) -> Dict[str, float]:
    """
    Compute all features for a single PIL image.
    Returns a flat dict of scalar features.
    """
    img = img.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    arr = np.asarray(img)
    rgb = _to_float_rgb(arr)

    # Basic per-channel stats
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    feats: Dict[str, float] = {
        "r_mean": float(r.mean()), "r_std": float(r.std()),
        "g_mean": float(g.mean()), "g_std": float(g.std()),
        "b_mean": float(b.mean()), "b_std": float(b.std()),
    }

    # Indices
    maps = {
        "ndvi_gr": ndvi_gr(rgb),
        "ndvi_rb": ndvi_rb(rgb),
        "ndwi_gb": ndwi_gb(rgb),
        "ndwi_bg": ndwi_bg(rgb),
        "vari": vari(rgb),
        "exg": exg(rgb),
        "cive": cive(rgb),
        "colorfulness_px": colorfulness(rgb),
    }

    # HSV aggregates
    _, s, v = hsv_features(rgb)
    maps["saturation"] = s
    maps["brightness"] = v

    # Aggregate each map
    for k, m in maps.items():
        feats.update(aggregate_map_stats(k, m))

    # Global scalar colorfulness
    feats["colorfulness_img"] = image_colorfulness_scalar(rgb)

    return feats


# -------------------------
# I/O helpers
# -------------------------

def _list_images(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in _IMG_EXTS]


def process_directory(
    input_dir: str,
    output_csv: str,
    image_size: int = 64,
) -> None:
    """
    Walk input_dir, compute features for each image, write CSV with:
    path,<features...>
    """
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    paths = _list_images(root)
    if not paths:
        raise RuntimeError(f"No images found under: {input_dir}")

    rows = []
    for p in tqdm(paths, desc="Extracting RGB indices"):
        try:
            img = Image.open(p)
            feats = extract_rgb_indices_features(img, image_size=image_size)
            row = {"path": str(p.resolve())}
            row.update(feats)
            rows.append(row)
        except Exception as e:
            # Skip corrupted images but continue
            print(f"[WARN] Failed {p}: {e}")

    df = pd.DataFrame(rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Wrote {len(df)} rows to {output_csv}")


# -------------------------
# CLI
# -------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Compute RGB-derived indices/features for images.")
    ap.add_argument("--input_dir", type=str, required=True, help="Root folder with class subfolders or images")
    ap.add_argument("--output_csv", type=str, required=True, help="Path to save features CSV")
    ap.add_argument("--image_size", type=int, default=64, help="Resize edge length before feature extraction")
    return ap


def main():
    args = build_argparser().parse_args()
    process_directory(
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        image_size=args.image_size,
    )


if __name__ == "__main__":
    main()
