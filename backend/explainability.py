"""Pure PyTorch Grad-CAM++ explainability for EfficientNetB0 + CBAM (low-memory)."""

from __future__ import annotations

import base64
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from backend.model_loader import ModelBundle
from backend.prediction import run_prediction
from backend.preprocessing import IMAGE_SIZE, get_display_image


def _encode_png_base64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG image.")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _compute_gradcam_plusplus(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    tensor: torch.Tensor,
    class_idx: int,
) -> np.ndarray:
    """Compute Grad-CAM++ activation map using forward/backward hooks."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    fwd_handle = target_layer.register_forward_hook(lambda _, __, out: activations.append(out))
    bwd_handle = target_layer.register_full_backward_hook(lambda _, __, grad_out: gradients.append(grad_out[0]))

    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(tensor)
            score = logits[0, class_idx]
            score.backward()

        acts = activations[0].detach()[0]   # (C, H, W)
        grads = gradients[0].detach()[0]    # (C, H, W)

        grads_2 = grads.pow(2)
        grads_3 = grads.pow(3)
        sum_acts = acts.sum(dim=(1, 2), keepdim=True)
        denom = 2.0 * grads_2 + sum_acts * grads_3 + 1e-8
        alpha = grads_2 / denom
        weights = (alpha * F.relu(grads)).sum(dim=(1, 2))  # (C,)

        cam = F.relu((weights[:, None, None] * acts).sum(dim=0))
        cam_np = cam.cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)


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

    target_layer = bundle.model.feature_extractor.eff_features[-1]
    tensor = input_tensor.to(bundle.device).requires_grad_(True)
    cam_raw = _compute_gradcam_plusplus(bundle.model, target_layer, tensor, cls_idx)

    cam_224 = np.clip(cv2.resize(cam_raw, (IMAGE_SIZE, IMAGE_SIZE)), 0.0, 1.0)
    heatmap_bgr = cv2.applyColorMap((cam_224 * 255).astype(np.uint8), cv2.COLORMAP_JET)

    display_bgr = cv2.cvtColor((get_display_image(img_bgr, IMAGE_SIZE) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    overlay_bgr = cv2.addWeighted(display_bgr, 0.55, heatmap_bgr, 0.45, 0)

    return {
        "predicted_class": pred["predicted_class"],
        "predicted_index": pred["predicted_index"],
        "target_class": bundle.display_names[cls_idx],
        "confidence": pred["confidence"],
        "confidence_percent": pred["confidence_percent"],
        "probabilities": pred["probabilities"],
        "class_names": pred["class_names"],
        "heatmap_base64": _encode_png_base64(heatmap_bgr),
        "overlay_base64": _encode_png_base64(overlay_bgr),
        "target_layer": "feature_extractor.eff_features[-1]",
    }
