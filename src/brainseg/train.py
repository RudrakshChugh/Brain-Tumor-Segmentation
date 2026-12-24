"""Training loop with patient-wise validation and checkpointing."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import (
    assert_no_patient_overlap,
    discover_slices,
    patient_ids,
    records_for_patients,
    save_split,
    split_patients,
    summarise,
)
from .dataset import BrainSliceDataset
from .losses import DiceBCELoss
from .metrics import aggregate_slice_metrics, dice_score, hd95, iou_score, precision, sensitivity
from .model import build_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


@torch.no_grad()
def evaluate_loader(model, loader, device, threshold: float = 0.5) -> tuple[dict, list[dict]]:
    model.eval()
    rows: list[dict] = []
    all_probabilities: list[np.ndarray] = []
    all_truths: list[np.ndarray] = []
    for batch in loader:
        images = batch["image"].to(device)
        logits = model(images)
        probabilities = torch.sigmoid(logits).cpu().numpy()
        all_probabilities.append(probabilities[:, 0].astype(np.float16))
        all_truths.append(batch["mask"].numpy()[:, 0] > 0)
        predictions = probabilities > threshold
        truths = batch["mask"].numpy()
        for i in range(len(predictions)):
            pred = predictions[i, 0] > 0
            truth = truths[i, 0] > 0
            rows.append(
                {
                    "patient_id": batch["patient_id"][i],
                    "image_path": batch["image_path"][i],
                    "dice": dice_score(pred, truth),
                    "iou": iou_score(pred, truth),
                    "sensitivity": sensitivity(pred, truth),
                    "precision": precision(pred, truth),
                    "hd95": hd95(pred, truth),
                    "truth_pixels": int(truth.sum()),
                    "pred_pixels": int(pred.sum()),
                }
            )
    metrics = aggregate_slice_metrics(rows)
    probabilities = np.concatenate(all_probabilities)
    truths = np.concatenate(all_truths)
    metrics["max_probability"] = float(probabilities.max())
    metrics["pred_positive_fraction"] = float((probabilities > threshold).mean())
    best_threshold, best_dice = threshold, metrics["dice"]
    for candidate in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        dice_values = [
            dice_score(probabilities[i] > candidate, truths[i])
            for i in range(len(truths))
            if truths[i].any()
        ]
        candidate_dice = float(np.nanmean(dice_values)) if dice_values else 0.0
        if candidate_dice > best_dice:
            best_threshold, best_dice = candidate, candidate_dice
    metrics["best_threshold"] = float(best_threshold)
    metrics["best_threshold_dice"] = float(best_dice)
    return metrics, rows


def train(config: dict) -> dict:
    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg, model_cfg, train_cfg = config["data"], config["model"], config["training"]
    output_dir = Path(config["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    records = discover_slices(data_cfg["root"])
    split = split_patients(
        patient_ids(records),
        seed=seed,
        val_fraction=float(data_cfg.get("val_fraction", 0.15)),
        test_fraction=float(data_cfg.get("test_fraction", 0.15)),
    )
    assert_no_patient_overlap(split)
    save_split(split, output_dir / "split.json")
    summary = summarise(records, split)
    print(json.dumps({"device": str(device), "data": summary}, indent=2))

    image_size = int(data_cfg.get("image_size", 256))
    datasets = {
        name: BrainSliceDataset(
            records_for_patients(records, patients),
            image_size=image_size,
            augment=(name == "train"),
            seed=seed,
        )
        for name, patients in split.items()
    }
    train_records = records_for_patients(records, split["train"])
    tumour_weight = float(train_cfg.get("tumour_slice_weight", 1.0))
    sample_weights = []
    for record in train_records:
        with Image.open(record.mask) as mask:
            has_tumour = mask.getextrema()[1] > 0
        sample_weights.append(tumour_weight if has_tumour else 1.0)
    train_sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True
    )
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=int(train_cfg.get("batch_size", 16)),
            shuffle=False,
            sampler=train_sampler if name == "train" else None,
            num_workers=int(train_cfg.get("num_workers", 2)),
            pin_memory=torch.cuda.is_available(),
        )
        for name, dataset in datasets.items()
    }

    model = build_model(str(model_cfg.get("name", "unet")), base_channels=int(model_cfg.get("base_channels", 32))).to(device)
    print(f"Parameters: {count_parameters(model):,}")
    criterion = DiceBCELoss(pos_weight=float(train_cfg.get("pos_weight", 10.0))).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(train_cfg.get("epochs", 60))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    use_amp = bool(train_cfg.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    patience = int(train_cfg.get("patience", 12))

    history: list[dict] = []
    best_val_dice = -math.inf
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        running_loss, seen = 0.0, 0
        for batch in loaders["train"]:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(images), masks)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            running_loss += loss.item() * len(images)
            seen += len(images)
        scheduler.step()

        val_metrics, _ = evaluate_loader(model, loaders["val"], device)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "val_hd95": val_metrics["hd95"],
            "val_max_probability": val_metrics.get("max_probability"),
            "val_pred_positive_fraction": val_metrics.get("pred_positive_fraction"),
            "val_best_threshold": val_metrics.get("best_threshold"),
            "val_best_threshold_dice": val_metrics.get("best_threshold_dice"),
            "seconds": round(time.time() - started, 1),
        }
        history.append(row)
        print(json.dumps(row))

        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "split": split,
                    "best_val_dice": best_val_dice,
                    "epoch": epoch,
                },
                output_dir / "best.pt",
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping after {epoch} epochs")
                break

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    result = {"best_val_dice": best_val_dice, "epochs_run": len(history), "data": summary}
    (output_dir / "train_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result
