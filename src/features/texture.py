# src/features/texture.py
"""
Texture features for EuroSAT-like imagery (pure NumPy + PIL, no heavy deps).

Provided features (all scalar, per image):
- Grayscale stats: mean, std, variance, energy, entropy
- Sobel edge magnitude stats: mean, std, p25/p50/p75
- GLCM (co-occurrence, quantized to L=32 levels, 4 directions, d=1):
    contrast, dissimilarity, homogeneity, ASM, energy, correlation
  (averaged across directions)
- Local Binary Pattern (LBP, 8-neighborhood, radius=1):
    lbp_mean, lbp_std, lbp_hist_entropy, lbp_uniform_ratio

Also includes a CLI to batch-process a directory and save a CSV.

Example:
    python -m src.features.texture \\
        --input_dir data/raw/EuroSAT_RGB \\
        --output_csv data/interim/texture_features.csv \\
        --image_size 64
"""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import pandas as pd
from tqdm import tqdm

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_EPS = 1e-8


# -------------------------
# Utilities
# -------------------------

def _to_gray_float(img: Image.Image, image_size: int = 64) -> np.ndarray:
    """
    Convert PIL image to grayscale float32 array in [0,1] with shape (H,W).
    """
    g = img.convert("L").resize((image_size, image_size), Image.BILINEAR)
    arr = np.asarray(g)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _pad_reflect(x: np.ndarray, pad: int) -> np.ndarray:
    return np.pad(x, pad_width=((pad, pad), (pad, pad)), mode="reflect")


def _convolve2d(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """
    Simple 2D convolution with 'same' output size and reflect padding.
    x: (H,W), k: (kh,kw)
    """
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    xp = _pad_reflect(x, max(ph, pw))
    H, W = x.shape
    out = np.zeros_like(x, dtype=np.float32)
    # Use direct convolution (fast enough for small images like 64x64)
    for i in range(H):
        for j in range(W):
            region = xp[i:i+kh, j:j+kw]
            out[i, j] = float(np.sum(region * k))
    return out


def _percentiles(x: np.ndarray, qs=(25, 50, 75)) -> Tuple[float, ...]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return tuple(0.0 for _ in qs)
    return tuple(float(np.percentile(x, q)) for q in qs)


def _hist_entropy(values: np.ndarray, bins: int = 256) -> float:
    """
    Shannon entropy (base e) of histogram for values in [0,1].
    """
    v = values.ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    hist, _ = np.histogram(v, bins=bins, range=(0.0, 1.0), density=False)
    p = hist.astype(np.float64)
    s = p.sum()
    if s <= 0:
        return 0.0
    p /= s
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


# -------------------------
# Grayscale stats
# -------------------------

def grayscale_stats(gray: np.ndarray) -> Dict[str, float]:
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    var = float(np.var(gray))
    energy = float(np.sum(gray ** 2) / gray.size)
    ent = _hist_entropy(gray, bins=256)
    return {
        "gray_mean": mean,
        "gray_std": std,
        "gray_var": var,
        "gray_energy": energy,
        "gray_entropy": ent,
    }


# -------------------------
# Sobel edges
# -------------------------

_SOBEL_X = np.array([[1, 0, -1],
                     [2, 0, -2],
                     [1, 0, -1]], dtype=np.float32)

_SOBEL_Y = np.array([[1, 2, 1],
                     [0, 0, 0],
                     [-1, -2, -1]], dtype=np.float32)

def sobel_features(gray: np.ndarray) -> Dict[str, float]:
    gx = _convolve2d(gray, _SOBEL_X)
    gy = _convolve2d(gray, _SOBEL_Y)
    mag = np.sqrt(gx * gx + gy * gy)
    p25, p50, p75 = _percentiles(mag, (25, 50, 75))
    return {
        "sobel_mean": float(np.mean(mag)),
        "sobel_std": float(np.std(mag)),
        "sobel_p25": p25,
        "sobel_p50": p50,
        "sobel_p75": p75,
    }


# -------------------------
# GLCM (quantized co-occurrence)
# -------------------------

def _quantize(gray: np.ndarray, levels: int = 32) -> np.ndarray:
    # Map [0,1] -> {0,..,L-1}
    q = np.clip((gray * levels).astype(np.int32), 0, levels - 1)
    return q

def _glcm_one_direction(q: np.ndarray, levels: int, dr: int, dc: int) -> np.ndarray:
    """
    Build GLCM for one offset (dr,dc), distance 1.
    q: quantized image (H,W), int in [0,levels-1]
    """
    H, W = q.shape
    # valid region after shift
    r0 = max(0, -dr)
    r1 = min(H, H - dr)
    c0 = max(0, -dc)
    c1 = min(W, W - dc)
    a = q[r0:r1, c0:c1]
    b = q[r0+dr:r1+dr, c0+dc:c1+dc]
    glcm = np.zeros((levels, levels), dtype=np.float64)
    # accumulate counts
    for i in range(a.shape[0]):
        ai = a[i]
        bi = b[i]
        # vectorized row update
        for j in range(a.shape[1]):
            glcm[ai[j], bi[j]] += 1.0
    # symmetrize
    glcm = glcm + glcm.T
    # normalize
    s = glcm.sum()
    if s > 0:
        glcm /= s
    return glcm

def _glcm_props(p: np.ndarray) -> Dict[str, float]:
    """
    Compute standard Haralick-like properties from normalized GLCM p.
    """
    L = p.shape[0]
    i = np.arange(L, dtype=np.float64)
    j = np.arange(L, dtype=np.float64)
    I, J = np.meshgrid(i, j, indexing="ij")

    # Means and stds over marginal distributions
    px = p.sum(axis=1)
    py = p.sum(axis=0)

    mux = (i * px).sum()
    muy = (j * py).sum()
    sigx = math.sqrt(max(((i - mux) ** 2 * px).sum(), _EPS))
    sigy = math.sqrt(max(((j - muy) ** 2 * py).sum(), _EPS))

    contrast = ((I - J) ** 2 * p).sum()
    dissimilarity = (np.abs(I - J) * p).sum()
    homogeneity = (p / (1.0 + (I - J) ** 2)).sum()
    asm = (p * p).sum()
    energy = math.sqrt(asm)
    # Correlation
    corr = 0.0
    if sigx > 0 and sigy > 0:
        corr = (((I - mux) * (J - muy) * p).sum()) / (sigx * sigy)

    return {
        "glcm_contrast": float(contrast),
        "glcm_dissimilarity": float(dissimilarity),
        "glcm_homogeneity": float(homogeneity),
        "glcm_asm": float(asm),
        "glcm_energy": float(energy),
        "glcm_correlation": float(corr),
    }

def glcm_features(gray: np.ndarray, levels: int = 32) -> Dict[str, float]:
    q = _quantize(gray, levels=levels)
    # 4 directions (d=1): 0°, 90°, 45°, 135°
    offsets = [(0, 1), (1, 0), (1, 1), (-1, 1)]
    props_sum = None
    for dr, dc in offsets:
        p = _glcm_one_direction(q, levels=levels, dr=dr, dc=dc)
        props = _glcm_props(p)
        if props_sum is None:
            props_sum = {k: v for k, v in props.items()}
        else:
            for k, v in props.items():
                props_sum[k] += v
    # average across directions
    for k in props_sum:
        props_sum[k] = float(props_sum[k] / len(offsets))
    return props_sum


# -------------------------
# LBP (Local Binary Pattern)
# -------------------------

# 8-neighborhood offsets (clockwise)
_LBP_OFF = [(-1, -1), (-1, 0), (-1, 1),
            (0, 1), (1, 1), (1, 0),
            (1, -1), (0, -1)]

def _lbp_image(gray: np.ndarray) -> np.ndarray:
    """
    Basic LBP with 8 neighbors, radius=1, compare neighbors to center.
    Returns uint8 map (0..255).
    """
    H, W = gray.shape
    out = np.zeros((H, W), dtype=np.uint8)
    # Avoid border (set to zero)
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            center = gray[r, c]
            code = 0
            for bit, (dr, dc) in enumerate(_LBP_OFF):
                nval = gray[r + dr, c + dc]
                code |= (1 << bit) if nval >= center else 0
            out[r, c] = code
    return out

def _is_uniform_lbp(code: int) -> bool:
    """
    Uniform pattern: at most two 0-1 transitions in circular binary string of length 8.
    """
    bits = [(code >> b) & 1 for b in range(8)]
    # circular transitions
    transitions = 0
    for i in range(8):
        if bits[i] != bits[(i + 1) % 8]:
            transitions += 1
    return transitions <= 2

def lbp_features(gray: np.ndarray) -> Dict[str, float]:
    lbp = _lbp_image(gray)
    vals = lbp.astype(np.float32) / 255.0
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    # Histogram (256 bins) to compute entropy
    hist, _ = np.histogram(lbp, bins=256, range=(0, 256), density=False)
    total = hist.sum()
    if total > 0:
        p = hist.astype(np.float64) / total
        p_nz = p[p > 0]
        ent = float(-(p_nz * np.log(p_nz)).sum())
    else:
        ent = 0.0
    # Uniform ratio
    # Sample a subset for speed on larger images
    H, W = lbp.shape
    sample = lbp[1:H-1:2, 1:W-1:2].ravel()
    if sample.size == 0:
        uni_ratio = 0.0
    else:
        uni = sum(1 for code in sample if _is_uniform_lbp(int(code)))
        uni_ratio = float(uni / sample.size)
    return {
        "lbp_mean": mean,
        "lbp_std": std,
        "lbp_hist_entropy": ent,
        "lbp_uniform_ratio": uni_ratio,
    }


# -------------------------
# High-level feature extractor
# -------------------------

def extract_texture_features(img: Image.Image, image_size: int = 64) -> Dict[str, float]:
    """
    Compute all texture features for a single PIL image.
    """
    gray = _to_gray_float(img, image_size=image_size)

    feats: Dict[str, float] = {}
    feats.update(grayscale_stats(gray))
    feats.update(sobel_features(gray))
    feats.update(glcm_features(gray, levels=32))
    feats.update(lbp_features(gray))

    return feats


# -------------------------
# Batch processing I/O
# -------------------------

def _list_images(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in _IMG_EXTS]

def process_directory(
    input_dir: str,
    output_csv: str,
    image_size: int = 64,
) -> None:
    """
    Walk input_dir, compute texture features for each image, write CSV with:
    path,<features...>
    """
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    paths = _list_images(root)
    if not paths:
        raise RuntimeError(f"No images found under: {input_dir}")

    rows = []
    for p in tqdm(paths, desc="Extracting texture features"):
        try:
            img = Image.open(p)
            feats = extract_texture_features(img, image_size=image_size)
            row = {"path": str(p.resolve())}
            row.update(feats)
            rows.append(row)
        except Exception as e:
            print(f"[WARN] Failed {p}: {e}")

    df = pd.DataFrame(rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Wrote {len(df)} rows to {output_csv}")


# -------------------------
# CLI
# -------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Compute texture features for images.")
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
