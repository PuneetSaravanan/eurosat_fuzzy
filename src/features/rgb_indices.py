# src/features/rgb_indices.py

import argparse
import math
import os
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
from PIL import Image
import pandas as pd
from tqdm import tqdm

_EPS = 1e-6
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# checks that an image is a float rgb image 
def _to_float_rgb(arr: np.ndarray) -> np.ndarray:

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
        # If inputs are 0-255 floats, scale down
        if arr.max() > 1.5:
            arr = arr / 255.0

    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected 3 channels, got {arr.shape}")
    return np.clip(arr, 0.0, 1.0)


def _percentiles(x: np.ndarray, qs=(25, 50, 75)) -> Tuple[float, ...]:
    return tuple(np.percentile(x, q) if np.isfinite(x).any() else 0.0 for q in qs)

# gets the NDVI for the image in green and red
def ndvi_gr(rgb: np.ndarray) -> np.ndarray:
    # Equation is (G - R) / (G + R)

    r = rgb[..., 0]
    g = rgb[..., 1]
    return (g - r) / (g + r + _EPS)

# does the NDVI but for red and blue this time
def ndvi_rb(rgb: np.ndarray) -> np.ndarray:
    # equation here is (R - B) / (R + B)

    r = rgb[..., 0]
    b = rgb[..., 2]
    return (r - b) / (r + b + _EPS)

# does the NDWI for green and blue
def ndwi_gb(rgb: np.ndarray) -> np.ndarray:

    # equation is (G - B) / (G + B)

    g = rgb[..., 1]
    b = rgb[..., 2]
    return (g - b) / (g + b + _EPS)

# does NDWI but inverse with blue and green
def ndwi_bg(rgb: np.ndarray) -> np.ndarray:
    g = rgb[..., 1]; b = rgb[..., 2]
    return (b - g) / (b + g + _EPS)

# computes the vari for an image
def vari(rgb: np.ndarray) -> np.ndarray:

    # equation here (G - R) / (G + R - B)
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    return (g - r) / (g + r - b + _EPS)

# computes the exess green for an image
def exg(rgb: np.ndarray) -> np.ndarray:

    # this equation is ExG = 2*G - R - B  (then normalized to [-1,1] by dividing by 2)

    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    exg_raw = 2.0 * g - r - b
    # Normalize to approximately [-1,1] range for stability
    return exg_raw / 2.0

# calculates the color index of veg extract for hte image
def cive(rgb: np.ndarray) -> np.ndarray:

    # equation CIVE = 0.441*R - 0.811*G + 0.385*B + 18.78745

    r = rgb[..., 0] * 255.0
    g = rgb[..., 1] * 255.0
    b = rgb[..., 2] * 255.0
    idx = 0.441 * r - 0.811 * g + 0.385 * b + 18.78745

    return idx / 255.0

# convert to HSV and return the hue, saaturation and the brightness or value
def hsv_features(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    import colorsys
    h = np.zeros(rgb.shape[:2], dtype=np.float32)
    s = np.zeros_like(h)
    v = np.zeros_like(h)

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

# computes how colorful an image is using Hasler & Süsstrunk method
def colorfulness(rgb: np.ndarray) -> np.ndarray:

    # equation is: 
    # rg = R - G
    # yb = 0.5*(R + G) - B
    # Per-pixel colorfulness = sqrt(std_rg^2 + std_yb^2) + 0.3*sqrt(mean_rg^2 + mean_yb^2)

    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    # use the absolute value of the pixel
    return np.sqrt(rg ** 2 + yb ** 2)

# gets the overall colorfulness but as a scalar, still uses Hasler & Süsstrunk
def image_colorfulness_scalar(rgb: np.ndarray) -> float:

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

# aggregate the MAP stats for the image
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

# extracts the rgb indices of an image, runs all the functions for getting the indicse of an image.
def extract_rgb_indices_features(img: Image.Image, image_size: int = 64) -> Dict[str, float]:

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

# gets all the images in the diretory
def _list_images(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in _IMG_EXTS]

# processes the images that were found in the list
def process_directory(
    input_dir: str,
    output_csv: str,
    image_size: int = 64,
) -> None:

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
