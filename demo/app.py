"""Live demo for brain tumor FLAIR segmentation.

Research and education only. Not a medical device and not for diagnosis.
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
        sys.path.insert(0, str(_cand))
        break

from brainseg.inference import load_model, predict_image  # noqa: E402

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "best.pt"))
MODEL_URL = os.environ.get("MODEL_URL", "")

if not MODEL_PATH.exists() and MODEL_URL:
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

model = load_model(MODEL_PATH) if MODEL_PATH.exists() else None

CSS = """
.gradio-container { background: #f7f8fa !important; color: #111827 !important; max-width: 1180px !important; margin: 0 auto; font-family: Inter, -apple-system, "Segoe UI", Roboto, sans-serif; }
.hero { padding: 28px 4px 8px 4px; color: #111827 !important; }
.hero h1 { font-size: 34px; line-height: 1.15; margin: 0 0 10px 0; letter-spacing: -0.5px; }
.hero p { font-size: 16px; line-height: 1.55; margin: 0; max-width: 820px; opacity: 0.85; }
.metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0 6px 0; }
.metric { background: #ffffff; color: #111827 !important; border: 1px solid #d7dce3; border-radius: 10px; padding: 14px 16px; }
.metric .value { font-size: 24px; font-weight: 700; line-height: 1.1; }
.metric .label { font-size: 12px; text-transform: uppercase; letter-spacing: 0.6px; opacity: 0.65; margin-top: 4px; }
.note { color: #111827 !important; font-size: 13px; line-height: 1.55; opacity: 0.75; }
.footer { color: #111827 !important; border-top: 1px solid rgba(128,128,128,0.28); margin-top: 22px; padding-top: 14px; font-size: 13px; line-height: 1.6; opacity: 0.8; }

.hero h1, .hero p, .hero strong, .hero .value, .hero .label, .note, .note strong, .footer, .footer strong, .footer a { color: #111827 !important; }
.prose h1, .prose h2, .prose h3, .prose strong { color: #111827 !important; }
@media (max-width: 760px) { .metrics { grid-template-columns: repeat(2, 1fr); } .hero h1 { font-size: 27px; } }
"""

HEADER = """
<div class="hero">
  <h1 style="color:#111827">Brain Tumor Segmentation from MRI</h1>
  <p>This tool looks at one brain MRI slice and colours the tumor area red.
  You do not need any medical knowledge to try it.</p>
  <p style="margin-top:14px"><strong>How to use it</strong></p>
  <p>Step 1: Choose a sample slice below, or upload your own MRI slice.<br>
  Step 2: Press the blue <strong>Find tumor</strong> button.<br>
  Step 3: See the result. Red area means the model thinks that part is tumor.
  No red area means it found no tumor in that slice.</p>
  <div class="metrics">
    <div class="metric"><div class="value" style="color:#111827">0.668</div><div class="label" style="color:#374151">Accuracy score (Dice)</div></div>
    <div class="metric"><div class="value" style="color:#111827">110</div><div class="label" style="color:#374151">Patients used</div></div>
    <div class="metric"><div class="value" style="color:#111827">16</div><div class="label" style="color:#374151">New patients tested</div></div>
    <div class="metric"><div class="value" style="color:#111827">PyTorch</div><div class="label" style="color:#374151">Attention U-Net model</div></div>
  </div>
  <p class="note">The model was tested on patients it had never seen before, so the score above is an honest one.</p>
</div>
"""

FOOTER = """
<div class="footer">
  Built by <strong>Rudraksh Chugh</strong>.
  Code, results and failure analysis:
  <a href="https://github.com/RudrakshChugh/Brain-Tumor-Segmentation" target="_blank">GitHub repository</a>.
  <br>
  Research and education only. This is not a medical device and must not be used for diagnosis or clinical decisions.
  The model works on one FLAIR slice at a time, without 3D context or other MRI sequences, and small tumors can be missed.
</div>
"""


@(spaces.GPU(duration=60) if spaces else (lambda f: f))
def segment(image: Image.Image, threshold: float):
    if image is None:
        raise gr.Error("Upload a FLAIR MRI slice first.")
    if model is None:
        raise gr.Error("Model checkpoint is not configured yet.")
    result = predict_image(model, image, threshold=threshold)
    if result["tumour_pixels"] > 0:
        stats = (
            "The model found a tumor area in this slice.\n"
            f"It covers about {result['tumour_fraction']:.1%} of the slice "
            f"({result['tumour_pixels']:,} pixels).\n"
            "The red area in the result image is the marked tumor."
        )
    else:
        stats = (
            "The model found no tumor in this slice.\n"
            "That is why there is no red area in the result image."
        )
    return result["overlay"], Image.fromarray((result["mask"] * 255).astype("uint8")), stats


with gr.Blocks(title="Brain Tumor Segmentation from MRI", css=CSS, theme=gr.themes.Soft()) as demo:
    gr.HTML(HEADER)
    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type="pil", label="Step 1: Your MRI slice", height=380)
            threshold = gr.Slider(
                0.1, 0.9, value=0.5, step=0.05,
                label="Sensitivity (leave at 0.50)",
                info="Lower marks more area as tumor. 0.50 is the tested setting.",
            )
            with gr.Row():
                clear_btn = gr.Button("Clear")
                run_btn = gr.Button("Step 2: Find tumor", variant="primary")
            gr.HTML(
                '<p class="note">Best input: one axial FLAIR slice, no text or borders '
                "around the scan. Composite figures and screenshots of multiple scans "
                "will not work well.</p>"
            )
            gr.HTML('<p class="note"><strong>No MRI handy?</strong> Pick a sample slice below. '
                    "Two have a tumor, one is tumor-free, so you can see both outcomes.</p>")
            examples = gr.Examples(
                examples=[
                    ["examples/example_tumor_1.png", 0.5],
                    ["examples/example_tumor_2.png", 0.5],
                    ["examples/example_no_tumor.png", 0.5],
                ],
                inputs=[image_in, threshold],
                label="Try a sample: first two have a tumor, third has no tumor",
            )
        with gr.Column(scale=1):
            overlay_out = gr.Image(label="Step 3: Result, tumor shown in red", height=380)
            with gr.Row():
                mask_out = gr.Image(label="Tumor shape only (white area)", height=220)
                stats_out = gr.Textbox(label="What the model found", lines=5)
    gr.HTML(FOOTER)
    run_btn.click(segment, inputs=[image_in, threshold], outputs=[overlay_out, mask_out, stats_out])
    clear_btn.click(lambda: (None, None, None, ""), outputs=[image_in, overlay_out, mask_out, stats_out])

if __name__ == "__main__":
    demo.launch()
