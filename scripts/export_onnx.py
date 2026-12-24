"""Export a checkpoint to ONNX and verify output parity with PyTorch."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainseg.inference import load_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="model.onnx")
    parser.add_argument("--image-size", type=int, default=256)
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    dummy = torch.zeros(1, 1, args.image_size, args.image_size)
    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=["flair_slice"],
        output_names=["logits"],
        dynamic_axes={"flair_slice": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"Exported {args.out}")

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed; skipping parity check")
        return
    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    sample = np.random.default_rng(42).random((1, 1, args.image_size, args.image_size), dtype=np.float32)
    onnx_out = session.run(None, {"flair_slice": sample})[0]
    with torch.no_grad():
        torch_out = model(torch.from_numpy(sample)).numpy()
    max_diff = float(np.abs(onnx_out - torch_out).max())
    print(f"ONNX parity max abs diff: {max_diff:.2e}")
    if max_diff > 1e-4:
        raise SystemExit("ONNX parity check failed")


if __name__ == "__main__":
    main()
