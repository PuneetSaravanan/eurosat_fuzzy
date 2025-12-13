from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.features.rgb_indices import extract_rgb_indices_features
from src.features.texture import extract_texture_features
from src.fuzzy.infer import (
    infer_scores,
    predict_class,
    _load_config_or_defaults, 
    CLASS_IDS,
    CLASS_NAMES,
)


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# creates a list of the images in the folder to be processed
def list_images(root: str | Path) -> List[Path]:
    root = Path(root)
    return [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]

# calls the feature extraction for each image and then stores it
def extract_features_for_image(path: Path, image_size: int = 64) -> Dict[str, float]:
    img = Image.open(path)
    feats = {}
    feats.update(extract_rgb_indices_features(img, image_size=image_size))
    feats.update(extract_texture_features(img, image_size=image_size))
    feats["path"] = str(path.resolve())
    return feats

# saves off all those features to a CSV so you can use them later and not re extract which takes awhile
def build_features_csv(
    input_dir: str,
    features_csv: str,
    image_size: int = 64,
) -> str:
    paths = list_images(input_dir)
    if not paths:
        raise RuntimeError(f"No images found under {input_dir}")
    rows: List[Dict[str, float]] = []
    for p in tqdm(paths, desc="Extracting features"):
        try:
            rows.append(extract_features_for_image(p, image_size=image_size))
        except Exception as e:
            print(f"[WARN] Skipping {p}: {e}")
    df = pd.DataFrame(rows)
    Path(features_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(features_csv, index=False)
    return features_csv

# runs the fuzzy inference on an image and its features then returns the results and appends it to a data frame
def run_inference_df(
    df: pd.DataFrame,
    config_path: str | None = None,
    and_operator: str | None = None,
) -> pd.DataFrame:
    variables, rules, op_cfg = _load_config_or_defaults(config_path)
    and_op = and_operator or op_cfg

    preds = []
    for _, row in df.iterrows():
        scores, _ = infer_scores(row, variables, rules, and_operator=and_op)
        cls_id, cls_name = predict_class(scores)
        out = {
            "path": row["path"],
            "score_Vegetation": float(scores["Vegetation"]),
            "score_Water": float(scores["Water"]),
            "score_Urban": float(scores["Urban"]),
            "pred_class_id": int(cls_id),
            "pred_class_name": cls_name,
        }
        preds.append(out)
    return pd.DataFrame(preds)

# breaks our data set automatically into the train, validate, and test sets
def stratified_split(
    items: List[Tuple[str, int]],
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, List[Tuple[str, int]]]:
    assert abs(sum(split) - 1.0) < 1e-6
    rng = np.random.default_rng(seed)
    by_cls: Dict[int, List[Tuple[str, int]]] = {}
    for p, y in items:
        by_cls.setdefault(y, []).append((p, y))
    train, val, test = [], [], []
    for y, lst in by_cls.items():
        rng.shuffle(lst)
        n = len(lst)
        n_train = int(n * split[0])
        n_val = int(n * split[1])
        train.extend(lst[:n_train])
        val.extend(lst[n_train:n_train + n_val])
        test.extend(lst[n_train + n_val:])
    return {"train": train, "val": val, "test": test}

# creates a csv that holds which images are in which split set
def write_split_csvs(
    preds_df: pd.DataFrame,
    out_dir: str,
    split: Tuple[float, float, float],
    seed: int,
) -> Dict[str, str]:
    rows = [(r.path, int(r.pred_class_id)) for r in preds_df.itertuples(index=False)]
    parts = stratified_split(rows, split=split, seed=seed)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    out_paths = {}
    for name, lst in parts.items():
        df = pd.DataFrame(lst, columns=["path", "label"])
        path = Path(out_dir) / f"fuzzy_{name}.csv"
        df.to_csv(path, index=False)
        out_paths[name] = str(path.resolve())
    return out_paths

# creates the summary file 
def write_summary(preds_df: pd.DataFrame, out_dir: str) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    counts = preds_df["pred_class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    with (Path(out_dir) / "fuzzy_summary.txt").open("w") as f:
        total = int(len(preds_df))
        f.write(f"Total images: {total}\n\n")
        for name in CLASS_NAMES:
            f.write(f"{name}: {int(counts[name])}\n")


def main():
    ap = argparse.ArgumentParser(description="Generate fuzzy labels (3 classes) for EuroSAT-like images.")
    ap.add_argument("--input_dir", type=str, required=True, help="Root with class subfolders or images")
    ap.add_argument("--out_dir", type=str, required=True, help="Folder to write CSVs and intermediates")
    ap.add_argument("--image_size", type=int, default=64, help="Resize edge for feature extraction")
    ap.add_argument("--features_csv", type=str, default=None, help="If provided, reuse features from this CSV")
    ap.add_argument("--config", type=str, default=None, help="fuzzy.yaml with variables + rules")
    ap.add_argument("--and_operator", type=str, default=None, choices=["min", "prod"], help="Override AND operator")
    ap.add_argument("--split", type=str, default="0.7,0.15,0.15", help="Train,val,test ratios")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Feature extraction
    if args.features_csv:
        features_csv = args.features_csv
        df_feats = pd.read_csv(features_csv)
        if "path" not in df_feats.columns:
            raise ValueError("features_csv must include a 'path' column")
    else:
        features_csv = str(out_dir / "features.csv")
        features_csv = build_features_csv(args.input_dir, features_csv, image_size=args.image_size)
        df_feats = pd.read_csv(features_csv)

    # Fuzzy inference
    preds_df = run_inference_df(df_feats, config_path=args.config, and_operator=args.and_operator)
    preds_path = out_dir / "fuzzy_predictions.csv"
    preds_df.to_csv(preds_path, index=False)

    # Split into train/val/test CSVs with columns path,label (0 Vegetation, 1 Water, 2 Urban)
    split_tuple = tuple(float(x) for x in args.split.split(","))
    out_paths = write_split_csvs(preds_df, out_dir=str(out_dir), split=split_tuple, seed=args.seed)

    # Summary
    write_summary(preds_df, out_dir=str(out_dir))
    # print outs so you know whats happening
    print("Fuzzy labeling complete.")
    print(f"Features CSV: {features_csv}")
    print(f"Predictions CSV: {preds_path}")
    print(f"Train CSV: {out_paths['train']}")
    print(f"Val CSV:   {out_paths['val']}")
    print(f"Test CSV:  {out_paths['test']}")
    print("Class mapping:", {k: v for k, v in CLASS_IDS.items()})


if __name__ == "__main__":
    main()
