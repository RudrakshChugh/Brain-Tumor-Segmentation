"""Dataset discovery and strict patient-wise splitting.

The LGG dataset layout is one folder per patient, containing slice images
``<name>.tif`` and matching masks ``<name>_mask.tif``. On Kaggle the patient
folders sit inside a ``kaggle_3m`` directory, so discovery searches downward
for folders that actually contain mask files instead of assuming a fixed depth.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class SliceRecord:
    patient_id: str
    image: str
    mask: str


def discover_slices(root: str | Path) -> list[SliceRecord]:
    """Find every image/mask pair under ``root``, grouped by patient folder."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    # The Kaggle dataset ships the same slices twice (kaggle_3m/ and
    # lgg-mri-segmentation/). Dedupe by patient + mask filename, preferring
    # the kaggle_3m copy, so slices are never double-counted in training.
    by_key: dict[tuple[str, str], SliceRecord] = {}
    for mask_path in sorted(root.rglob("*_mask.tif")):
        image_path = mask_path.with_name(mask_path.name.replace("_mask.tif", ".tif"))
        if not image_path.exists():
            raise FileNotFoundError(f"Mask without matching image: {mask_path}")
        record = SliceRecord(
            patient_id=mask_path.parent.name,
            image=str(image_path),
            mask=str(mask_path),
        )
        key = (record.patient_id, mask_path.name)
        existing = by_key.get(key)
        if existing is None or (
            "kaggle_3m" in mask_path.parts and "kaggle_3m" not in Path(existing.mask).parts
        ):
            by_key[key] = record
    records = sorted(by_key.values(), key=lambda r: (r.patient_id, r.mask))
    if not records:
        raise ValueError(f"No *_mask.tif files found under {root}")
    return records


def patient_ids(records: list[SliceRecord]) -> list[str]:
    return sorted({r.patient_id for r in records})


def split_patients(
    patients: list[str],
    seed: int = 42,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, list[str]]:
    """Split patient IDs into train/val/test. No patient appears twice."""
    if len(patients) < 3:
        raise ValueError("Need at least 3 patients to split")
    shuffled = sorted(patients)
    random.Random(seed).shuffle(shuffled)

    n_test = max(1, round(len(shuffled) * test_fraction))
    n_val = max(1, round(len(shuffled) * val_fraction))
    test = sorted(shuffled[:n_test])
    val = sorted(shuffled[n_test : n_test + n_val])
    train = sorted(shuffled[n_test + n_val :])
    if not train:
        raise ValueError("Split left no training patients; reduce val/test fractions")
    return {"train": train, "val": val, "test": test}


def records_for_patients(
    records: list[SliceRecord], patients: list[str]
) -> list[SliceRecord]:
    keep = set(patients)
    return [r for r in records if r.patient_id in keep]


def assert_no_patient_overlap(split: dict[str, list[str]]) -> None:
    seen: dict[str, str] = {}
    for name, patients in split.items():
        for patient in patients:
            if patient in seen:
                raise ValueError(
                    f"Patient {patient} appears in both {seen[patient]} and {name}"
                )
            seen[patient] = name


def save_split(split: dict[str, list[str]], path: str | Path) -> None:
    assert_no_patient_overlap(split)
    Path(path).write_text(json.dumps(split, indent=2), encoding="utf-8")


def load_split(path: str | Path) -> dict[str, list[str]]:
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    assert_no_patient_overlap(split)
    return split


def summarise(records: list[SliceRecord], split: dict[str, list[str]]) -> dict:
    summary = {}
    for name, patients in split.items():
        subset = records_for_patients(records, patients)
        summary[name] = {"patients": len(patients), "slices": len(subset)}
    summary["total"] = {
        "patients": len(patient_ids(records)),
        "slices": len(records),
    }
    return summary


def records_to_dicts(records: list[SliceRecord]) -> list[dict]:
    return [asdict(r) for r in records]
