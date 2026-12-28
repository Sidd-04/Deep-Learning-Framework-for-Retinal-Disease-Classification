"""Inference utilities for EfficientNetB0 + CBAM."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch

from backend.model_loader import ModelBundle


def run_prediction(bundle: ModelBundle, input_tensor: torch.Tensor) -> Dict[str, Any]:
    """Run inference with torch.inference_mode() and return softmax probabilities."""
    if not bundle.loaded or bundle.model is None:
        raise RuntimeError(bundle.error or "Model is not loaded.")

    bundle.model.eval()
    with torch.inference_mode():
        probs = torch.softmax(bundle.model(input_tensor.to(bundle.device)), dim=1).cpu().numpy()[0]

    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    return {
        "predicted_class": bundle.display_names[idx],
        "predicted_index": idx,
        "confidence": round(conf, 6),
        "confidence_percent": round(conf * 100.0, 2),
        "probabilities": {n: round(float(p), 6) for n, p in zip(bundle.display_names, probs)},
        "class_names": bundle.display_names,
    }
