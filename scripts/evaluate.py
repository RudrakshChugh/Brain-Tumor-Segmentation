"""Evaluate a checkpoint on the held-out test patients."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainseg.evaluate import evaluate_checkpoint  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="results/test")
    args = parser.parse_args()
    evaluate_checkpoint(args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
