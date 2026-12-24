import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainseg.data import SliceRecord  # noqa: E402
from brainseg.dataset import BrainSliceDataset, normalise_flair  # noqa: E402


def test_normalise_returns_float32():
    image = np.random.default_rng(0).integers(0, 255, (32, 32)).astype(np.uint8)
    assert normalise_flair(image).dtype == np.float32


def test_dataset_tensors_are_float32(tmp_path):
    image_path = tmp_path / "slice.tif"
    mask_path = tmp_path / "slice_mask.tif"
    Image.fromarray(np.full((32, 32), 120, dtype=np.uint8)).save(image_path)
    Image.fromarray(np.zeros((32, 32), dtype=np.uint8)).save(mask_path)
    dataset = BrainSliceDataset(
        [SliceRecord("patient", str(image_path), str(mask_path))],
        image_size=32,
        augment=True,
    )
    item = dataset[0]
    assert item["image"].dtype == torch.float32
    assert item["mask"].dtype == torch.float32
