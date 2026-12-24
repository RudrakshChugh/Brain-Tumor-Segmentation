import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainseg.metrics import aggregate_slice_metrics, dice_score, iou_score  # noqa: E402


def test_perfect_overlap():
    mask = np.zeros((8, 8))
    mask[2:5, 2:5] = 1
    assert dice_score(mask, mask) == 1.0
    assert iou_score(mask, mask) == 1.0


def test_both_empty_is_nan_not_perfect():
    empty = np.zeros((8, 8))
    assert math.isnan(dice_score(empty, empty))
    assert math.isnan(iou_score(empty, empty))


def test_false_positive_on_empty_scores_zero():
    empty = np.zeros((8, 8))
    pred = np.zeros((8, 8))
    pred[0, 0] = 1
    assert dice_score(pred, empty) == 0.0


def test_aggregate_separates_empty_slices():
    rows = [
        {"dice": 0.8, "iou": 0.7, "sensitivity": 0.9, "precision": 0.8,
         "hd95": 3.0, "truth_pixels": 10, "pred_pixels": 9},
        {"dice": math.nan, "iou": math.nan, "sensitivity": math.nan,
         "precision": math.nan, "hd95": math.nan,
         "truth_pixels": 0, "pred_pixels": 0},
        {"dice": 0.0, "iou": 0.0, "sensitivity": math.nan, "precision": 0.0,
         "hd95": math.nan, "truth_pixels": 0, "pred_pixels": 5},
    ]
    result = aggregate_slice_metrics(rows)
    assert result["empty_slices"] == 2
    assert result["empty_slices_with_false_positive"] == 1
    assert result["dice"] == 0.4  # (0.8 + 0.0) / 2, empty-correct excluded
