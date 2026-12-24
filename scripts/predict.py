"""Predict a tumour mask for one FLAIR slice.

Example:
    python scripts/predict.py --checkpoint best.pt --image slice.tif --out outputs/pred
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainseg.inference import load_model, predict_image  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="outputs/prediction")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    result = predict_image(model, Image.open(args.image), threshold=args.threshold)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((result["mask"] * 255).astype("uint8")).save(out / "mask.png")
    result["overlay"].save(out / "overlay.png")
    stats = {k: result[k] for k in ("tumour_pixels", "tumour_fraction", "max_probability", "mean_probability")}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
