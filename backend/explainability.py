"""Grad-CAM++ explainability for EfficientNetB0 + CBAM."""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, Optional

import cv2
import matplotlib
import numpy as np
import torch
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from backend.model_loader import ModelBundle
from backend.prediction import run_prediction
from backend.preprocessing import IMAGE_SIZE, get_display_image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _to_base64_png(buf_bytes: bytes) -> str:
    return base64.b64encode(buf_bytes).decode("utf-8")


def generate_gradcam_explanation(
    bundle: ModelBundle,
    img_bgr: np.ndarray,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate Grad-CAM++ heatmap and overlay for the predicted or target class."""
    if not bundle.loaded or bundle.model is None:
        raise RuntimeError(bundle.error or "Model is not loaded.")

    pred = run_prediction(bundle, input_tensor)
    cls_idx = pred["predicted_index"] if target_class is None else int(target_class)
    if not 0 <= cls_idx < len(bundle.display_names):
        raise ValueError(f"Invalid target class index: {cls_idx}")

    target_layers = [bundle.model.feature_extractor.eff_features[-1]]
    tensor = input_tensor.to(bundle.device).requires_grad_(True)
    with torch.enable_grad():
        cam = GradCAMPlusPlus(model=bundle.model, target_layers=target_layers)
        cam_raw = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(cls_idx)])[0]

    cam_224 = np.clip(cv2.resize(cam_raw, (IMAGE_SIZE, IMAGE_SIZE)), 0.0, 1.0)
    overlay_rgb = show_cam_on_image(get_display_image(img_bgr, IMAGE_SIZE), cam_224, use_rgb=True)

    ok, ov_buf = cv2.imencode(".png", cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Failed to encode Grad-CAM overlay.")

    fig, ax = plt.subplots(figsize=(4.0, 3.8), dpi=150)
    try:
        im = ax.imshow(cam_224, cmap="jet", vmin=0.0, vmax=1.0)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=8)
        hm_buf = io.BytesIO()
        fig.savefig(hm_buf, format="png", bbox_inches="tight", pad_inches=0.05)
    finally:
        plt.close(fig)

    return {
        "predicted_class": pred["predicted_class"],
        "predicted_index": pred["predicted_index"],
        "target_class": bundle.display_names[cls_idx],
        "confidence": pred["confidence"],
        "confidence_percent": pred["confidence_percent"],
        "probabilities": pred["probabilities"],
        "class_names": pred["class_names"],
        "heatmap_base64": _to_base64_png(hm_buf.getvalue()),
        "overlay_base64": _to_base64_png(ov_buf.tobytes()),
        "target_layer": "feature_extractor.eff_features[-1]",
    }
