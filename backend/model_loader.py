"""EfficientNetB0 + CBAM model architecture and checkpoint loader."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import torch
from torch import nn
from torchvision import models

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("RETINAAI_MODEL_PATH", ROOT_DIR / "efficientnet_cbam_model.pth"))
LABEL_MAP_PATH = Path(os.getenv("RETINAAI_LABEL_MAP_PATH", ROOT_DIR / "label_map.pkl"))


# Reweights feature channels using global average and max pooling
class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        att = self.sigmoid(self.mlp(x.mean(dim=[2, 3])) + self.mlp(x.amax(dim=[2, 3])))
        return x * att.unsqueeze(-1).unsqueeze(-1)


# Reweights spatial locations using channel-wise average and max maps
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


# Applies sequential channel and spatial attention (CBAM)
class CBAM2D(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size=7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


# Extracts 1280-D retinal features using EfficientNetB0 + CBAM
class EfficientNet_CBAM_Extractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.eff_features = models.efficientnet_b0(weights=None).features
        self.cbam = CBAM2D(1280, reduction=16)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cbam(torch.relu(self.eff_features(x)))
        return self.flatten(self.pool(f))


# 4-class retinal disease classifier head on top of the extractor
class EfficientNet_CBAM_FineTune(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.feature_extractor = EfficientNet_CBAM_Extractor()
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.feature_extractor(x)))


@dataclass
class ModelBundle:
    model: Optional[EfficientNet_CBAM_FineTune]
    device: torch.device
    class_map: Dict[str, int]
    display_names: List[str]
    loaded: bool
    error: Optional[str] = None


# Loads the trained model weights and class label map once at startup
def load_model_bundle(
    model_path: Path = MODEL_PATH,
    label_map_path: Path = LABEL_MAP_PATH,
) -> ModelBundle:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)

    try:
        if not label_map_path.exists():
            raise FileNotFoundError(f"Label map not found: {label_map_path}")
        if not model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

        label_data = joblib.load(label_map_path)
        display_names = list(label_data["display_names"])

        model = EfficientNet_CBAM_FineTune(num_classes=len(display_names))
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        del state_dict
        model.to(device).eval()

        return ModelBundle(model, device, label_data["class_map"], display_names, True)
    except Exception as exc:
        return ModelBundle(None, device, {}, [], False, str(exc))
