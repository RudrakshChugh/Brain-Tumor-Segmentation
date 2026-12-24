"""Segmentation metrics with honest empty-mask handling.

A slice where both ground truth and prediction are empty is NOT scored as a
perfect 1.0 Dice. It is excluded from tumour Dice and reported separately as
an empty slice, so the headline number cannot be inflated by tumour-free
slices. False positives on empty slices are counted explicitly.
"""
from __future__ import annotations

import math

import numpy as np


def _as_bool(array) -> np.ndarray:
    return np.asarray(array) > 0


def dice_score(prediction, ground_truth) -> float:
    """Dice for one slice. NaN when both masks are empty."""
    pred, truth = _as_bool(prediction), _as_bool(ground_truth)
    if not pred.any() and not truth.any():
        return math.nan
    intersection = np.logical_and(pred, truth).sum()
    return float(2 * intersection / (pred.sum() + truth.sum()))


def iou_score(prediction, ground_truth) -> float:
    pred, truth = _as_bool(prediction), _as_bool(ground_truth)
    union = np.logical_or(pred, truth).sum()
    if union == 0:
        return math.nan
    return float(np.logical_and(pred, truth).sum() / union)


def sensitivity(prediction, ground_truth) -> float:
    pred, truth = _as_bool(prediction), _as_bool(ground_truth)
    if not truth.any():
        return math.nan
    return float(np.logical_and(pred, truth).sum() / truth.sum())


def precision(prediction, ground_truth) -> float:
    pred, truth = _as_bool(prediction), _as_bool(ground_truth)
    if not pred.any():
        return math.nan
    return float(np.logical_and(pred, truth).sum() / pred.sum())


def hd95(prediction, ground_truth) -> float:
    """95th-percentile Hausdorff distance in pixels. NaN if either is empty."""
    from scipy.ndimage import binary_erosion, distance_transform_edt

    pred, truth = _as_bool(prediction), _as_bool(ground_truth)
    if not pred.any() or not truth.any():
        return math.nan

    def surface(mask: np.ndarray) -> np.ndarray:
        return mask & ~binary_erosion(mask)

    pred_surface, truth_surface = surface(pred), surface(truth)
    dist_to_truth = distance_transform_edt(~truth_surface)
    dist_to_pred = distance_transform_edt(~pred_surface)
    distances = np.concatenate(
        [dist_to_truth[pred_surface], dist_to_pred[truth_surface]]
    )
    return float(np.percentile(distances, 95))


def aggregate_slice_metrics(rows: list[dict]) -> dict:
    """Aggregate per-slice metric dicts, keeping empty slices separate."""

    def mean_of(key: str) -> float:
        values = [r[key] for r in rows if not math.isnan(r[key])]
        return float(np.mean(values)) if values else math.nan

    empty_rows = [r for r in rows if r["truth_pixels"] == 0]
    return {
        "slices": len(rows),
        "tumour_slices": len(rows) - len(empty_rows),
        "empty_slices": len(empty_rows),
        "empty_slices_with_false_positive": sum(
            1 for r in empty_rows if r["pred_pixels"] > 0
        ),
        "dice": mean_of("dice"),
        "iou": mean_of("iou"),
        "sensitivity": mean_of("sensitivity"),
        "precision": mean_of("precision"),
        "hd95": mean_of("hd95"),
    }
