"""Gradio demo for Hugging Face Spaces.

Set MODEL_PATH to a local checkpoint, or MODEL_URL to a direct checkpoint URL.
Research demo only. Not a medical device and not for diagnosis.
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import gradio as gr
try:
    import spaces
except ImportError:
    spaces = None
from PIL import Image

_here = Path(__file__).resolve().parent
for _cand in (_here / "src", _here.parent / "src"):
    if _cand.exists():
        sys.path.insert(0, str(_cand)); break

from brainseg.inference import load_model, predict_image  # noqa: E402

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "best.pt"))
MODEL_URL = os.environ.get("MODEL_URL", "")

if not MODEL_PATH.exists() and MODEL_URL:
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

model = load_model(MODEL_PATH) if MODEL_PATH.exists() else None


@(spaces.GPU(duration=60) if spaces else (lambda f: f))
def segment(image: Image.Image, threshold: float):
    if model is None:
        raise gr.Error("Model checkpoint is not configured yet.")
    result = predict_image(model, image, threshold=threshold)
    stats = (
        f"Tumour pixels: {result['tumour_pixels']}\n"
        f"Tumour fraction: {result['tumour_fraction']:.2%}\n"
        f"Max probability: {result['max_probability']:.3f}"
    )
    return result["overlay"], Image.fromarray((result["mask"] * 255).astype("uint8")), stats


demo = gr.Interface(
    fn=segment,
    inputs=[
        gr.Image(type="pil", label="FLAIR MRI slice"),
        gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Threshold"),
    ],
    outputs=[
        gr.Image(label="Overlay"),
        gr.Image(label="Predicted mask"),
        gr.Textbox(label="Stats"),
    ],
    title="Brain Tumour Segmentation (FLAIR)",
    description=(
        "PyTorch U-Net trained with a strict patient-wise split on LGG MRI data. "
        "Upload a single FLAIR slice. Research demo only, not for diagnosis."
    ),
)

if __name__ == "__main__":
    demo.launch()
