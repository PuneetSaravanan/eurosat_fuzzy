# src/models/resnet18.py
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional, Dict, Any


class ResNet18Head(nn.Module):
    def __init__(self, in_features: int, num_classes: int = 3, dropout: float = 0.0):
        super().__init__()
        layers = []
        if dropout and dropout > 0:
            layers.append(nn.Dropout(p=float(dropout)))
        layers.append(nn.Linear(in_features, num_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class ResNet18_3C(nn.Module):
    """
    ResNet-18 backbone with a simple classification head for 3 classes.
    """
    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.0,
        in_channels: int = 3,
    ):
        super().__init__()

        # Load torchvision resnet18
        if pretrained:
            # torchvision 0.13+ uses weights API; fallback if older
            try:
                self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            except Exception:
                self.backbone = models.resnet18(pretrained=True)
        else:
            self.backbone = models.resnet18(weights=None)

        # Adapt first conv if in_channels != 3
        if in_channels != 3:
            old_conv = self.backbone.conv1
            self.backbone.conv1 = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            nn.init.kaiming_normal_(self.backbone.conv1.weight, mode="fan_out", nonlinearity="relu")

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head = ResNet18Head(in_features, num_classes=num_classes, dropout=dropout)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)  # (B, in_features)
        logits = self.head(feats)  # (B, num_classes)
        return logits

    @staticmethod
    def default_normalization() -> Dict[str, Any]:
        """
        Mean/std for ImageNet-pretrained ResNet. Use these in your transforms.
        """
        return {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        }


def get_model(
    num_classes: int = 3,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.0,
    in_channels: int = 3,
) -> nn.Module:
    return ResNet18_3C(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout=dropout,
        in_channels=in_channels,
    )


def load_checkpoint(model: nn.Module, checkpoint_path: str, map_location: Optional[str] = None) -> Dict[str, Any]:
    state = torch.load(checkpoint_path, map_location=map_location or "cpu")
    if "state_dict" in state:
        model.load_state_dict(state["state_dict"], strict=False)
    else:
        model.load_state_dict(state, strict=False)
    return state


__all__ = ["ResNet18_3C", "get_model", "load_checkpoint"]
