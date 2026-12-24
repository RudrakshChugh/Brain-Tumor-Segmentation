import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainseg.losses import DiceBCELoss  # noqa: E402
from brainseg.model import UNet, count_parameters  # noqa: E402


def test_unet_output_shape():
    model = UNet(base_channels=8)
    x = torch.randn(2, 1, 64, 64)
    y = model(x)
    assert y.shape == (2, 1, 64, 64)
    assert count_parameters(model) > 0


def test_loss_is_finite_and_backpropagates():
    model = UNet(base_channels=8)
    criterion = DiceBCELoss()
    x = torch.randn(2, 1, 64, 64)
    target = (torch.rand(2, 1, 64, 64) > 0.8).float()
    loss = criterion(model(x), target)
    loss.backward()
    assert torch.isfinite(loss)
