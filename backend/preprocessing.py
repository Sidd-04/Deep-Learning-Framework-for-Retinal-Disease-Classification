"""Image validation and CLAHE + ImageNet preprocessing matching training."""

from __future__ import annotations

import os
from typing import Tuple

import cv2
import numpy as np
import torch

IMAGE_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ALLOWED_EXTS = {".jpg", ".jpeg", ".png"}


class ImageValidationError(ValueError):
    """Raised when an uploaded image is invalid or corrupted."""


def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """Apply CLAHE to the L-channel of a BGR image."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_chan)
    return cv2.cvtColor(cv2.merge((cl, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


def preprocess_image(img_bgr: np.ndarray, apply_clahe_filter: bool = True) -> torch.Tensor:
    """CLAHE -> resize 224x224 -> ImageNet normalize -> (1, 3, 224, 224) tensor."""
    source = apply_clahe(img_bgr) if apply_clahe_filter else img_bgr
    resized = cv2.resize(source, (IMAGE_SIZE, IMAGE_SIZE))
    norm = (resized.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0)


def get_display_image(enhanced_bgr: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Convert an already CLAHE-enhanced BGR image to RGB float32 [0, 1] for Grad-CAM overlay."""
    rgb = cv2.cvtColor(cv2.resize(enhanced_bgr, (size, size)), cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def prepare_inputs(image_bytes: bytes, filename: str | None = None) -> Tuple[np.ndarray, torch.Tensor]:
    """Validate extension, decode image bytes, and return (clahe_bgr, input_tensor)."""
    ext = os.path.splitext(filename or "")[1].lower()
    if ext and ext not in ALLOWED_EXTS:
        raise ImageValidationError(f"Unsupported format '{ext}'. Please upload JPG, JPEG, or PNG.")
    if not image_bytes:
        raise ImageValidationError("Uploaded file is empty.")

    img_bgr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.size == 0:
        raise ImageValidationError("Could not decode image. File may be corrupted.")

    enhanced_bgr = apply_clahe(img_bgr)
    return enhanced_bgr, preprocess_image(enhanced_bgr, apply_clahe_filter=False)
