# src/train.py
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import build_dataloaders, EuroSAT3ClassDataset
from src.models.resnet18 import get_model, load_checkpoint


# ----------------------------
# Config / utils
# ----------------------------

def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(p: str | Path) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------
# Training / evaluation
# ----------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for x, y in tqdm(loader, desc="Train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * y.size(0)
        preds = logits.argmax(dim=1)
        total_correct += int((preds == y).sum().item())
        total += y.size(0)

    avg_loss = total_loss / max(total, 1)
    acc = total_correct / max(total, 1)
    return avg_loss, acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    n_classes = len(EuroSAT3ClassDataset.class_names())
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    for x, y in tqdm(loader, desc="Eval", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * y.size(0)

        preds = logits.argmax(dim=1)
        total_correct += int((preds == y).sum().item())
        total += y.size(0)

        for t, p in zip(y.view(-1).cpu().numpy(), preds.view(-1).cpu().numpy()):
            cm[t, p] += 1

    avg_loss = total_loss / max(total, 1)
    acc = total_correct / max(total, 1)
    return avg_loss, acc, cm


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    out_dir: str,
    best: bool = False,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    ensure_dir(out_dir)
    state = {
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    if extra:
        state.update(extra)
    name = "best.ckpt" if best else f"epoch_{epoch:03d}.ckpt"
    path = str(Path(out_dir) / name)
    torch.save(state, path)
    return path


def write_metrics_log(
    out_dir: str,
    history: List[Dict[str, Any]],
) -> None:
    import csv
    ensure_dir(out_dir)
    path = Path(out_dir) / "metrics.csv"
    fieldnames = list(history[0].keys()) if history else [
        "epoch", "train_loss", "train_acc", "val_loss", "val_acc"
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in history:
            w.writerow(row)


def write_confusion_matrix(out_dir: str, cm: np.ndarray, split_name: str, class_names: List[str]) -> None:
    ensure_dir(out_dir)
    np.save(Path(out_dir) / f"confusion_matrix_{split_name}.npy", cm)
    # Also write a readable txt
    with (Path(out_dir) / f"confusion_matrix_{split_name}.txt").open("w") as f:
        header = "pred→," + ",".join(class_names)
        f.write(header + "\n")
        for i, row in enumerate(cm):
            f.write(class_names[i] + "," + ",".join(str(int(v)) for v in row) + "\n")


# ----------------------------
# Main training entry
# ----------------------------

def run_training(
    data_cfg: Dict[str, Any],
    model_cfg: Dict[str, Any],
    resume: Optional[str] = None,
) -> None:
    # Seed and device
    seed = int(data_cfg.get("seed", 42))
    set_seed(seed)
    device = torch.device(model_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    # Data
    root = data_cfg["root"]
    batch_size = int(data_cfg.get("batch_size", 64))
    num_workers = int(data_cfg.get("num_workers", 4))
    image_size = int(data_cfg.get("image_size", 64))
    split = tuple(data_cfg.get("split", [0.7, 0.15, 0.15]))

    fuzzy_csv_train = data_cfg.get("fuzzy_csv_train", None)
    fuzzy_csv_val = data_cfg.get("fuzzy_csv_val", None)
    fuzzy_csv_test = data_cfg.get("fuzzy_csv_test", None)

    train_loader, val_loader, test_loader = build_dataloaders(
        root=root,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        split=split,
        seed=seed,
        fuzzy_csv_train=fuzzy_csv_train,
        fuzzy_csv_val=fuzzy_csv_val,
        fuzzy_csv_test=fuzzy_csv_test,
    )

    # Model
    num_classes = int(model_cfg.get("num_classes", 3))
    pretrained = bool(model_cfg.get("pretrained", False))  # default False to match dataset transforms
    freeze_backbone = bool(model_cfg.get("freeze_backbone", False))
    dropout = float(model_cfg.get("dropout", 0.0))
    in_channels = int(model_cfg.get("in_channels", 3))

    model = get_model(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout=dropout,
        in_channels=in_channels,
    ).to(device)

    # Optim / sched / loss
    epochs = int(model_cfg.get("epochs", 20))
    lr = float(model_cfg.get("lr", 1e-3))
    weight_decay = float(model_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    out_dir = model_cfg.get("out_dir", "outputs/run_default")
    ensure_dir(out_dir)

    start_epoch = 1
    best_val_acc = -1.0
    history: List[Dict[str, Any]] = []

    if resume:
        try:
            state = load_checkpoint(model, resume, map_location=str(device))
            if "optimizer" in state:
                optimizer.load_state_dict(state["optimizer"])
            if "epoch" in state:
                start_epoch = int(state["epoch"]) + 1
            best_val_acc = float(state.get("best_val_acc", best_val_acc))
            print(f"Resumed from {resume} at epoch {start_epoch-1}")
        except Exception as e:
            print(f"Failed to resume from {resume}: {e}")

    print(f"Device: {device} | Params (trainable): {count_params(model):,}")
    print(f"Classes: {EuroSAT3ClassDataset.class_names()}")

    # Train
    patience = int(model_cfg.get("early_stop_patience", 10))
    patience_counter = 0

    for epoch in range(start_epoch, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, val_cm = evaluate(model, val_loader, criterion, device)

        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "train_acc": round(tr_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(f"train_loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        # Save per-epoch checkpoint
        save_checkpoint(model, optimizer, epoch, out_dir, best=False, extra={"best_val_acc": best_val_acc})
        write_confusion_matrix(out_dir, val_cm, "val", EuroSAT3ClassDataset.class_names())
        write_metrics_log(out_dir, history)

        # Track best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, optimizer, epoch, out_dir, best=True, extra={"best_val_acc": best_val_acc})
            patience_counter = 0
            print(f"New best val_acc: {best_val_acc:.4f} (saved best.ckpt)")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping")
                break

    # Final test with best checkpoint if present
    best_path = Path(out_dir) / "best.ckpt"
    if best_path.exists():
        load_checkpoint(model, str(best_path), map_location=str(device))
        print(f"Loaded best checkpoint for test: {best_path.name}")

    test_loss, test_acc, test_cm = evaluate(model, test_loader, criterion, device)
    write_confusion_matrix(out_dir, test_cm, "test", EuroSAT3ClassDataset.class_names())
    print(f"\nTest: loss={test_loss:.4f}  acc={test_acc:.4f}")
    with (Path(out_dir) / "TEST_METRICS.txt").open("w") as f:
        f.write(f"test_loss={test_loss:.6f}\n")
        f.write(f"test_acc={test_acc:.6f}\n")


# ----------------------------
# CLI
# ----------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train ResNet18 on EuroSAT 3-class (crisp or fuzzy labels)")
    ap.add_argument("--data_config", type=str, default="configs/data.yaml",
                    help="YAML with dataset/root/splits/batch_size/... and optional fuzzy_csv_* paths")
    ap.add_argument("--model_config", type=str, default="configs/model.yaml",
                    help="YAML with model/training settings")
    ap.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    return ap


def main():
    args = build_argparser().parse_args()
    data_cfg = load_yaml(args.data_config)
    model_cfg = load_yaml(args.model_config)
    # Safety: ensure output dir exists
    ensure_dir(model_cfg.get("out_dir", "outputs/run_default"))
    run_training(data_cfg, model_cfg, resume=args.resume)


if __name__ == "__main__":
    main()
