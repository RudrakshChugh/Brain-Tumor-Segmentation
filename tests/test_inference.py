import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainseg.inference import make_overlay, preprocess  # noqa: E402
from brainseg.model import AttentionUNet, build_model, count_parameters  # noqa: E402


def test_attention_unet_shape():
    model = AttentionUNet(base_channels=8)
    output = model(torch.zeros(1, 1, 64, 64))
    assert output.shape == (1, 1, 64, 64)
    assert count_parameters(model) > 0


def test_build_model_names():
    assert build_model("unet", base_channels=4) is not None
    assert build_model("attention", base_channels=4) is not None


def test_preprocess_and_overlay():
    image = Image.fromarray(np.full((40, 40), 100, dtype=np.uint8))
    tensor = preprocess(image, image_size=32)
    assert tensor.shape == (1, 1, 32, 32)
    assert tensor.dtype == torch.float32
    overlay = make_overlay(image, np.ones((32, 32), dtype=np.uint8))
    assert overlay.size == (32, 32)
