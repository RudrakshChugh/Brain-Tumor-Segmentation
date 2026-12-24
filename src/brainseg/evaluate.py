"""Held-out test evaluation: per-slice, per-patient, failure cases."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import discover_slices, records_for_patients
from .dataset import BrainSliceDataset
from .metrics import aggregate_slice_metrics
from .model import build_model
from .train import evaluate_loader


def _clean(value):
    return None if isinstance(value, float) and math.isnan(value) else value


def evaluate_checkpoint(checkpoint_path: str | Path, output_dir: str | Path) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config, split = checkpoint["config"], checkpoint["split"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = discover_slices(config["data"]["root"])
    test_records = records_for_patients(records, split["test"])
    dataset = BrainSliceDataset(
        test_records, image_size=int(config["data"].get("image_size", 256))
    )
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=2)

    model = build_model(str(config["model"].get("name", "unet")), base_channels=int(config["model"].get("base_channels", 32))).to(device)
    model.load_state_dict(checkpoint["model_state"])

    overall, rows = evaluate_loader(model, loader, device)

    by_patient: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_patient[row["patient_id"]].append(row)
    patient_metrics = {
        patient: {k: _clean(v) for k, v in aggregate_slice_metrics(patient_rows).items()}
        for patient, patient_rows in sorted(by_patient.items())
    }
    patient_dice = [
        m["dice"] for m in patient_metrics.values() if m["dice"] is not None
    ]
    failures = sorted(
        [r for r in rows if r["truth_pixels"] > 0],
        key=lambda r: r["dice"],
    )[:20]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "test_per_slice.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    result = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "best_val_dice": checkpoint.get("best_val_dice"),
        "test_overall": {k: _clean(v) for k, v in overall.items()},
        "test_mean_patient_dice": (
            sum(patient_dice) / len(patient_dice) if patient_dice else None
        ),
        "test_patients": patient_metrics,
        "worst_tumour_slices": [
            {k: _clean(v) for k, v in row.items()} for row in failures
        ],
    }
    (output_dir / "test_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: result[k] for k in
                      ("checkpoint_epoch", "best_val_dice", "test_overall",
                       "test_mean_patient_dice")}, indent=2))
    return result
