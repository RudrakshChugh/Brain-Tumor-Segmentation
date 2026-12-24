"""Single-slice inference helpers shared by CLI, API and demo."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .dataset import normalise_flair
from .model import build_model


def load_model(checkpoint_path: str | Path, device: str = "cpu") -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    model_cfg = config.get("model", {})
    model = build_model(
        str(model_cfg.get("name", "unet")),
        base_channels=int(model_cfg.get("base_channels", 32)),
    )
    model.load_state_dict(checkpoint.get("model_state") or checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def preprocess(image: Image.Image, image_size: int = 256) -> torch.Tensor:
    gray = image.convert("L").resize((image_size, image_size), Image.BILINEAR)
    array = normalise_flair(np.asarray(gray))
    return torch.from_numpy(array).unsqueeze(0).unsqueeze(0).float()


@torch.no_grad()
def predict_probability(
    model: torch.nn.Module, image: Image.Image, image_size: int = 256
) -> np.ndarray:
    device = next(model.parameters()).device
    tensor = preprocess(image, image_size).to(device)
    probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
    return probability.astype(np.float32)


def make_overlay(image: Image.Image, mask: np.ndarray) -> Image.Image:
    base = image.convert("RGB").resize((mask.shape[1], mask.shape[0]), Image.BILINEAR)
    array = np.asarray(base).astype(np.float32)
    red = np.zeros_like(array)
    red[..., 0] = 255
    alpha = (mask > 0)[..., None].astype(np.float32) * 0.45
    blended = array * (1 - alpha) + red * alpha
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def predict_image(
    model: torch.nn.Module,
    image: Image.Image,
    threshold: float = 0.5,
    image_size: int = 256,
) -> dict:
    probability = predict_probability(model, image, image_size)
    mask = (probability >= threshold).astype(np.uint8)
    overlay = make_overlay(image, mask)
    return {
        "probability": probability,
        "mask": mask,
        "overlay": overlay,
        "tumour_pixels": int(mask.sum()),
        "tumour_fraction": float(mask.mean()),
        "max_probability": float(probability.max()),
        "mean_probability": float(probability.mean()),
    }


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
