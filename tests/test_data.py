import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainseg.data import (  # noqa: E402
    assert_no_patient_overlap,
    discover_slices,
    patient_ids,
    split_patients,
)


def make_dataset(root: Path, patients: int = 10, slices: int = 3) -> None:
    for p in range(patients):
        folder = root / "kaggle_3m" / f"TCGA_CS_{p:04d}"
        folder.mkdir(parents=True)
        for s in range(slices):
            image = np.full((16, 16), 100, dtype=np.uint8)
            mask = np.zeros((16, 16), dtype=np.uint8)
            mask[4:8, 4:8] = 255
            Image.fromarray(image).save(folder / f"slice_{s}.tif")
            Image.fromarray(mask).save(folder / f"slice_{s}_mask.tif")


def test_discover_pairs(tmp_path):
    make_dataset(tmp_path)
    records = discover_slices(tmp_path)
    assert len(records) == 30
    assert len(patient_ids(records)) == 10


def test_split_has_no_patient_overlap(tmp_path):
    make_dataset(tmp_path, patients=20)
    records = discover_slices(tmp_path)
    split = split_patients(patient_ids(records), seed=42)
    assert_no_patient_overlap(split)
    assert sum(len(v) for v in split.values()) == 20
    assert all(split[name] for name in ("train", "val", "test"))


def test_split_is_deterministic():
    patients = [f"p{i}" for i in range(50)]
    assert split_patients(patients, seed=7) == split_patients(patients, seed=7)


def test_discover_dedupes_duplicate_dataset_copies(tmp_path):
    make_dataset(tmp_path, patients=2, slices=2)
    # Second copy of the same patients, as in the Kaggle dataset layout.
    import shutil

    shutil.copytree(tmp_path / "kaggle_3m", tmp_path / "lgg-mri-segmentation")
    records = discover_slices(tmp_path)
    assert len(records) == 4
    assert all("kaggle_3m" in r.mask for r in records)
