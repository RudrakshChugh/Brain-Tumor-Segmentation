"""PyTorch dataset: per-slice intensity normalisation + light augmentation."""
from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .data import SliceRecord


def normalise_flair(image: np.ndarray) -> np.ndarray:
    """Clip to 0.5-99.5 percentile of non-zero voxels, scale to [0, 1]."""
    image = image.astype(np.float32)
    nonzero = image[image > 0]
    if nonzero.size == 0:
        return np.zeros_like(image)
    low, high = np.percentile(nonzero, [0.5, 99.5])
    if high <= low:
        high = low + 1.0
    return np.clip((image - low) / (high - low), 0.0, 1.0).astype(np.float32)


class BrainSliceDataset(Dataset):
    def __init__(
        self,
        records: list[SliceRecord],
        image_size: int = 256,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image = np.array(Image.open(record.image).convert("L"))
        mask = np.array(Image.open(record.mask).convert("L"))

        if image.shape != (self.image_size, self.image_size):
            image = np.array(
                Image.fromarray(image).resize(
                    (self.image_size, self.image_size), Image.BILINEAR
                )
            )
            mask = np.array(
                Image.fromarray(mask).resize(
                    (self.image_size, self.image_size), Image.NEAREST
                )
            )

        image = normalise_flair(image)
        mask = (mask > 0).astype(np.float32)

        if self.augment:
            rng = random.Random(self.seed + index + random.randrange(10**6))
            if rng.random() < 0.5:
                image, mask = np.fliplr(image), np.fliplr(mask)
            if rng.random() < 0.5:
                image, mask = np.flipud(image), np.flipud(mask)
            rotations = rng.randrange(4)
            if rotations:
                image = np.rot90(image, rotations)
                mask = np.rot90(mask, rotations)
            # Mild intensity jitter; masks are never intensity-augmented.
            image = np.clip(
                image * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0, 1
            ).astype(np.float32)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0),
            "mask": torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0),
            "patient_id": record.patient_id,
            "image_path": record.image,
        }
