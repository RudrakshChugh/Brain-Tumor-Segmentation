"""FastAPI inference service for FLAIR tumour segmentation.

Research demo only. Not a medical device and not for diagnosis.
"""
from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brainseg.inference import image_to_png_bytes, load_model, predict_image  # noqa: E402

MODEL_PATH = os.environ.get("MODEL_PATH", "best.pt")
app = FastAPI(title="Brain Tumour Segmentation API", version="1.0.0")
_model = None


def get_model():
    global _model
    if _model is None:
        if not Path(MODEL_PATH).exists():
            raise HTTPException(status_code=503, detail=f"Model checkpoint not found at {MODEL_PATH}")
        _model = load_model(MODEL_PATH)
    return _model


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_path": MODEL_PATH, "model_loaded": _model is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...), threshold: float = 0.5) -> dict:
    try:
        image = Image.open(io.BytesIO(await file.read()))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read uploaded image") from exc
    result = predict_image(get_model(), image, threshold=threshold)
    return {
        "tumour_pixels": result["tumour_pixels"],
        "tumour_fraction": result["tumour_fraction"],
        "max_probability": result["max_probability"],
        "overlay_png_base64": base64.b64encode(image_to_png_bytes(result["overlay"])).decode(),
        "disclaimer": "Research demo only. Not for diagnosis or clinical use.",
    }
