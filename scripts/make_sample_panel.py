"""Build a sample prediction panel from held-out test slices.

Rows are representative cases picked from per-slice test metrics: a strong
case, a typical case, a weak case, and a tumor-free slice. Columns are the
input FLAIR slice, ground truth mask, predicted mask, and overlay.

Run where the dataset and checkpoint are available, for example on Kaggle:

    python scripts/make_sample_panel.py \
        --per-slice results/raw/attention_test_per_slice.csv \
        --checkpoint best.pt \
        --out assets/sample_predictions.png
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image, ImageDraw

from brainseg.inference import load_model, predict_image


def pick_cases(rows: list[dict]) -> list[tuple[str, dict]]:
    tumor = [r for r in rows if int(r["truth_pixels"]) > 500 and r["dice"]]
    tumor.sort(key=lambda r: float(r["dice"]))
    empty = [r for r in rows if int(r["truth_pixels"]) == 0]
    empty.sort(key=lambda r: int(r["pred_pixels"]))
    cases = [
        ("Strong case", tumor[-1]),
        ("Typical case", tumor[len(tumor) // 2]),
        ("Weak case", tumor[len(tumor) // 10]),
    ]
    if empty:
        cases.append(("Tumor-free slice", empty[len(empty) // 2]))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-slice", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="assets/sample_predictions.png")
    args = parser.parse_args()

    rows = list(csv.DictReader(open(args.per_slice, newline="")))
    cases = pick_cases(rows)
    model = load_model(args.checkpoint)

    tile, label_h, header_h = 256, 26, 30
    cols = ["FLAIR slice", "Ground truth", "Prediction", "Overlay"]
    panel = Image.new("RGB", (tile * 4, header_h + (tile + label_h) * len(cases)), "white")
    draw = ImageDraw.Draw(panel)
    for j, name in enumerate(cols):
        draw.text((j * tile + 10, 8), name, fill="black")

    for i, (title, row) in enumerate(cases):
        image_path = Path(row["image_path"])
        mask_path = image_path.with_name(image_path.stem + "_mask" + image_path.suffix)
        image = Image.open(image_path).convert("L").resize((tile, tile))
        truth = Image.open(mask_path).convert("L").resize((tile, tile), Image.NEAREST)
        result = predict_image(model, image, threshold=0.5)
        pred = Image.fromarray((result["mask"] * 255).astype("uint8"))
        tiles = [image.convert("RGB"), truth.convert("RGB"), pred.convert("RGB"), result["overlay"]]
        y = header_h + i * (tile + label_h)
        dice = row["dice"] or "n/a"
        draw.text((10, y + 6), f"{title}   patient {row['patient_id']}   Dice {float(dice):.3f}" if dice != "n/a" else f"{title}   patient {row['patient_id']}", fill="black")
        for j, tile_img in enumerate(tiles):
            panel.paste(tile_img, (j * tile, y + label_h))
        print(title, row["patient_id"], "dice", dice, "truth", row["truth_pixels"], "pred", row["pred_pixels"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.save(out)
    print("saved", out, panel.size)


if __name__ == "__main__":
    main()
