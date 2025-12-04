# src/data/dataset.py
import csv
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# EuroSAT (RGB) class folders (10)
EUROSAT_10 = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

# Map 10 crisp classes -> 3 meta-classes
# 0 = Vegetation, 1 = Water, 2 = Urban
TEN_TO_THREE: Dict[str, int] = {
    "AnnualCrop": 0,
    "Forest": 0,
    "HerbaceousVegetation": 0,
    "Pasture": 0,
    "PermanentCrop": 0,
    "River": 1,
    "SeaLake": 1,
    "Residential": 2,
    "Highway": 2,
    "Industrial": 2,
}

THREE_NAMES = ["Vegetation", "Water", "Urban"]


def default_transforms(image_size: int = 64, train: bool = False):
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.ToTensor(),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


class EuroSAT3ClassDataset(Dataset):
    """
    Loads EuroSAT RGB images and yields 3-class labels.
    If fuzzy_csv is provided, labels come from that CSV.
    Otherwise, labels are mapped from original 10 classes via TEN_TO_THREE.
    """
    def __init__(
        self,
        root: str,
        split: str,                         # "train" | "val" | "test"
        samples: List[Tuple[str, int]],
        transform=None,
        fuzzy_csv: Optional[str] = None,    # CSV with columns: path,label (0/1/2)
    ):
        self.root = Path(root)
        self.split = split
        self.transform = transform or default_transforms(train=(split == "train"))
        if fuzzy_csv:
            self.items = self._load_from_fuzzy_csv(fuzzy_csv)
        else:
            self.items = samples  # list[(abs_path, label_0_2)]

    def _load_from_fuzzy_csv(self, csv_path: str) -> List[Tuple[str, int]]:
        items = []
        csv_file = Path(csv_path)
        with csv_file.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                p = row["path"]
                y = int(row["label"])
                # Accept absolute or relative paths; resolve relative to root
                img_path = Path(p)
                if not img_path.is_absolute():
                    img_path = (self.root / p).resolve()
                if img_path.exists():
                    items.append((str(img_path), y))
        if not items:
            raise RuntimeError(f"No items found from fuzzy CSV: {csv_path}")
        return items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        img_path, y = self.items[idx]
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)
        return img, y

    @staticmethod
    def class_names() -> List[str]:
        return THREE_NAMES


def _gather_all_images(root: str) -> List[Tuple[str, int]]:
    """
    Traverse EuroSAT folder structure:
    root/
      AnnualCrop/
        *.jpg
      Forest/
        *.jpg
      ...
    Returns list of (abs_img_path, label_0_2) using TEN_TO_THREE.
    """
    root = Path(root)
    out = []
    for cls_name in EUROSAT_10:
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            # Skip silently to allow partial subsets
            continue
        label3 = TEN_TO_THREE[cls_name]
        for p in cls_dir.glob("**/*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                out.append((str(p.resolve()), label3))
    if not out:
        raise RuntimeError(
            f"No images found. Expected EuroSAT folders under: {root}\n"
            f"Found classes present: {[d.name for d in root.iterdir() if d.is_dir()]}"
        )
    return out


def _split_indices(
    items: List[Tuple[str, int]],
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42
) -> Dict[str, List[Tuple[str, int]]]:
    """
    Stratified-ish split by shuffling within each class, preserving ratios.
    """
    assert abs(sum(split) - 1.0) < 1e-6, "split must sum to 1.0"
    random.seed(seed)

    # group by class
    by_cls: Dict[int, List[Tuple[str, int]]] = {}
    for path, y in items:
        by_cls.setdefault(y, []).append((path, y))

    train, val, test = [], [], []
    for y, lst in by_cls.items():
        random.shuffle(lst)
        n = len(lst)
        n_train = int(n * split[0])
        n_val = int(n * split[1])
        train.extend(lst[:n_train])
        val.extend(lst[n_train:n_train + n_val])
        test.extend(lst[n_train + n_val:])
    return {"train": train, "val": val, "test": test}


def build_dataloaders(
    root: str,
    batch_size: int = 64,
    num_workers: int = 4,
    image_size: int = 64,
    split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    fuzzy_csv_train: Optional[str] = None,
    fuzzy_csv_val: Optional[str] = None,
    fuzzy_csv_test: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates train/val/test DataLoaders.
    If fuzzy_csv_* provided, those splits use fuzzy labels; else crisp-mapped labels.
    """
    all_items = _gather_all_images(root)
    parts = _split_indices(all_items, split=split, seed=seed)

    t_train = default_transforms(image_size=image_size, train=True)
    t_eval = default_transforms(image_size=image_size, train=False)

    train_set = EuroSAT3ClassDataset(
        root=root,
        split="train",
        samples=parts["train"],
        transform=t_train,
        fuzzy_csv=fuzzy_csv_train,
    )
    val_set = EuroSAT3ClassDataset(
        root=root,
        split="val",
        samples=parts["val"],
        transform=t_eval,
        fuzzy_csv=fuzzy_csv_val,
    )
    test_set = EuroSAT3ClassDataset(
        root=root,
        split="test",
        samples=parts["test"],
        transform=t_eval,
        fuzzy_csv=fuzzy_csv_test,
    )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Quick smoke test (adjust root before running):
    # Expected structure:
    # data/raw/EuroSAT_RGB/
    #   AnnualCrop/, Forest/, ..., SeaLake/
    root_dir = "data/raw/EuroSAT_RGB"
    if os.path.isdir(root_dir):
        tl, vl, te = build_dataloaders(root=root_dir, batch_size=8, num_workers=0, image_size=64)
        xb, yb = next(iter(tl))
        print("Train batch:", xb.shape, yb.shape, "classes:", EuroSAT3ClassDataset.class_names())
    else:
        print(f"Set correct root. Not found: {root_dir}")
