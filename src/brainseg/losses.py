"""Loss functions for imbalanced binary segmentation."""
from __future__ import annotations

import torch
from torch import nn


class DiceBCELoss(nn.Module):
    """Soft Dice + binary cross-entropy, averaged per sample.

    Empty-mask samples still contribute through BCE, which penalises false
    positives on tumour-free slices.
    """

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0,
                 smooth: float = 1.0, pos_weight: float | None = None) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.register_buffer(
            "pos_weight",
            torch.tensor([pos_weight]) if pos_weight else None,
            persistent=False,
        )
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probabilities = torch.sigmoid(logits)
        dims = tuple(range(1, logits.ndim))
        intersection = (probabilities * targets).sum(dims)
        denominator = probabilities.sum(dims) + targets.sum(dims)
        dice = 1.0 - (2 * intersection + self.smooth) / (denominator + self.smooth)
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=None if self.pos_weight is None else self.pos_weight.to(logits.device)
        )
        return self.dice_weight * dice.mean() + self.bce_weight * bce
