<p align="center">
  <h1 align="center">Brain Tumor Segmentation from MRI using Attention U-Net</h1>
  <p align="center">
    <strong>Pixel-level segmentation of FLAIR abnormality in lower-grade glioma MRI, built in PyTorch with strict patient-wise evaluation and a deployable inference stack.</strong>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/Architecture-Attention%20U--Net-green" alt="Attention U-Net">
    <img src="https://img.shields.io/badge/Metric-Dice%20%2B%20HD95-purple" alt="Dice and HD95">
    <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
    <img src="https://img.shields.io/badge/Export-ONNX-blue" alt="ONNX">
  </p>
  <p align="center">
    <a href="https://huggingface.co/spaces/RudrakshChugh/brain-tumor-segmentation"><strong>Live Demo on Hugging Face</strong></a>
  </p>
</p>

---

## Overview

Brain tumor segmentation means marking the tumor region pixel by pixel in an MRI scan. It is a hard problem because tumors are often small, irregular in shape, and surrounded by a much larger amount of normal tissue.

This project segments FLAIR abnormality in lower-grade glioma MRI slices. It started as a TensorFlow U-Net and was rebuilt in PyTorch with a stricter evaluation protocol, a model comparison under identical conditions, and a complete inference setup: a command line tool, a FastAPI service, a Docker image, an ONNX export, and a live web demo.

> **Key point:** the data is split by patient, not by slice. No patient appears in more than one of train, validation, and test, so the reported scores come from patients the model has never seen. Slice-level splitting leaks patient information between train and test and makes results look better than they are.

---

## System Architecture

```mermaid
graph TD
    A[FLAIR MRI Slice] --> B[Resize to 256x256]
    B --> C[Per-slice Percentile Normalisation]
    C --> D[Attention U-Net]

    D --> E[Encoder]
    E --> F[Bottleneck]
    F --> G[Decoder]
    E -.->|Attention-gated Skip Connections| G

    G --> H[Sigmoid Output]
    H --> I[Probability Map]
    I --> J[Threshold 0.5]
    J --> K[Predicted Mask and Overlay]

    K --> L{Evaluation}
    L --> M[Dice and IoU]
    L --> N[HD95]
    L --> O[Per-patient Dice]

    classDef input fill:#d4edda,stroke:#28a745,stroke-width:2px,color:#333;
    classDef model fill:#cce5ff,stroke:#004085,stroke-width:2px,color:#333;
    classDef output fill:#fff3cd,stroke:#ffc107,stroke-width:2px,color:#333;
    classDef eval fill:#f8d7da,stroke:#dc3545,stroke-width:2px,color:#333;

    class A,B,C input;
    class D,E,F,G,H model;
    class I,J,K output;
    class L,M,N,O eval;
```

---

## Results

Two models were trained under the same patient-wise split, seed, and training setup. The held-out test set has 16 patients and 540 slices.

| Model | Test Dice | IoU | Sensitivity | Precision | HD95 | Mean Patient Dice |
|---|---|---|---|---|---|---|
| Vanilla U-Net | 0.651 | 0.557 | 0.794 | 0.692 | 13.20 | 0.630 |
| **Attention U-Net** | **0.668** | **0.586** | **0.807** | **0.713** | **10.59** | 0.630 |

The attention model was selected for deployment. Its best validation Dice was 0.591 at epoch 40, with early stopping at 52 epochs. The vanilla model reached 0.553 at epoch 59. On tumor slices only, the attention model scored a Dice of 0.782 at threshold 0.5.

A few evaluation choices worth noting:

- Dice is reported instead of pixel accuracy, because the tumor occupies a small part of each slice and accuracy stays high even when the model predicts nothing.
- Empty slices are handled honestly. A slice with no tumor and no prediction is excluded from the average instead of scoring a perfect 1.0, and an empty slice with a false positive prediction scores 0.
- False positives on tumor-free slices are counted separately: 33 of 348 for the attention model and 23 of 348 for the vanilla model.
- HD95 measures boundary error, so it catches cases where the predicted region overlaps well but the edges are off.

Full metrics are stored in `results/results.json`, and per-slice test metrics for all 540 slices are in `results/raw/attention_test_per_slice.csv`.

### Sample Predictions

Held-out test patients, so none of these slices were seen in training. Rows show a strong case, a typical case, a weak case where most of the tumor is missed, and a tumor-free slice where the model correctly predicts nothing.

<p align="center">
  <img src="assets/sample_predictions.png" width="900">
</p>

### Training Curves

<p align="center">
  <img src="assets/training_curves.png" width="800">
</p>

### Failure Cases

The worst held-out tumor slices are listed in `results/failure_cases.csv`. The most common failure is a completely missed small tumor, where the predicted mask comes out empty. Performance also varies a lot between patients, from a Dice of 0.93 for the best test patient to 0.16 for the worst, which is expected with only 110 patients in the dataset.

---

## Dataset

### LGG MRI Segmentation Dataset

- **Source:** Kaggle, `mateuszbuda/lgg-mri-segmentation`
- 110 patients and 3,929 FLAIR slices with manually annotated abnormality masks
- 1,373 slices contain tumor and 2,556 are tumor-free, so about 65 percent of slices are empty
- Images are resized to `256 x 256` and normalised per slice using intensity percentiles

| Split | Patients | Slices |
|---|---|---|
| Train | 78 | 2,845 |
| Validation | 16 | 544 |
| Test | 16 | 540 |

The split is generated deterministically from a fixed seed and saved with the run, and the code checks that patient sets do not overlap between splits.

---

## Methodology

```text
FLAIR MRI slices
  -> Patient-wise train, validation, test split
  -> Resize and per-slice normalisation
  -> Augmentation: flips, 90 degree rotations, intensity jitter
  -> Attention U-Net with Dice and weighted BCE loss
  -> AdamW with cosine schedule and mixed precision
  -> Early stopping on validation Dice
  -> Held-out test evaluation: Dice, IoU, HD95, per-patient scores
  -> ONNX export, FastAPI service, and live demo
```

One training problem is worth mentioning. With 65 percent empty slices, a plain loss lets the model collapse into predicting empty masks everywhere, because that is safe on most slices. The fix was a weighted binary cross-entropy term with positive class weight 10, tumor slices oversampled 3 times, and a lower learning rate. Validation logs also track the maximum predicted probability and the best threshold Dice, so a collapse is visible immediately instead of hiding behind a falling training loss.

---

## Model Architecture

| Stage | Description |
|---|---|
| **Encoder** | Convolution blocks with GroupNorm and SiLU activations |
| **Downsampling** | Strided convolutions across four levels, base width 32 channels |
| **Bottleneck** | Deepest feature extraction at the lowest resolution |
| **Decoder** | Upsampling blocks that rebuild the full resolution mask |
| **Skip Connections** | Attention gates filter encoder features before they join the decoder |
| **Output** | `1 x 1` convolution producing one probability per pixel |

The vanilla U-Net baseline uses the same backbone without attention gates, which keeps the comparison fair. The deployed attention model has 7,893,269 parameters.

---

## Deployment

The trained model is served in three ways:

- **Live demo:** a Gradio app on [Hugging Face Spaces](https://huggingface.co/spaces/RudrakshChugh/brain-tumor-segmentation). Upload a FLAIR slice, adjust the threshold, and see the overlay, mask, and tumor pixel count.
- **API:** a FastAPI service with `/health` and `/predict` endpoints, packaged with a Dockerfile.
- **ONNX:** the model exports to ONNX with a parity check against PyTorch. The maximum absolute difference between outputs was 1.34e-05.

Measured on the development laptop, CPU inference takes about 264 ms per 256x256 slice. The API was smoke tested end to end, with `/health` returning ok and `/predict` returning 200 with an overlay and disclaimer.

Model weights are hosted with the demo on Hugging Face rather than stored in this repository.

---

## Repository Structure

```text
├── app/
│   └── main.py                 # FastAPI service
├── assets/
│   ├── sample_predictions.png  # Held-out sample predictions
│   └── training_curves.png     # Training and validation curves
├── configs/
│   ├── base.yaml               # Vanilla U-Net training config
│   └── attention.yaml          # Attention U-Net training config
├── demo/
│   ├── app.py                  # Gradio demo for Hugging Face Spaces
│   └── requirements.txt
├── docs/
│   ├── data_card.md            # Dataset details and split protocol
│   └── model_card.md           # Intended use, results, and limitations
├── results/
│   ├── failure_cases.csv       # Worst held-out tumor slices
│   ├── results.json            # Verified metrics for both models
│   └── raw/                    # Training history and per-slice test metrics
├── scripts/
│   ├── audit_dataset.py        # Dataset counts and split summary
│   ├── evaluate.py             # Held-out test evaluation
│   ├── export_onnx.py          # ONNX export with parity check
│   ├── make_assets.py          # Training curves and failure case list
│   ├── make_sample_panel.py    # Sample prediction panel from test slices
│   ├── predict.py              # Single image inference
│   └── train.py                # Training entry point
├── src/brainseg/
│   ├── data.py                 # Patient discovery and patient-wise split
│   ├── dataset.py              # Slice loading, normalisation, augmentation
│   ├── evaluate.py             # Test metrics and per-patient breakdown
│   ├── inference.py            # Checkpoint loading and prediction
│   ├── losses.py               # Dice and weighted BCE loss
│   ├── metrics.py              # Dice, IoU, HD95, sensitivity, precision
│   ├── model.py                # Vanilla and attention U-Net
│   └── train.py                # Training loop with early stopping
├── tests/                      # Unit tests for data, metrics, model, inference
├── Dockerfile
├── requirements.txt
├── requirements-api.txt
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

### 2. Run Inference

Download the checkpoint from the Hugging Face Space, then:

```bash
python scripts/predict.py --checkpoint best.pt --image slice.tif --out outputs/prediction
```

This saves the predicted mask and an overlay image.

### 3. Train

Training was done on Kaggle with a T4 GPU. The configs point at the Kaggle dataset path, so update `data.root` in the config if you run it elsewhere.

```bash
python scripts/train.py --config configs/base.yaml
python scripts/train.py --config configs/attention.yaml
python scripts/evaluate.py --checkpoint outputs/attention-run/best.pt --out outputs/test
```

### 4. Serve the API

```bash
pip install -r requirements-api.txt
MODEL_PATH=best.pt uvicorn app.main:app --reload
```

Or with Docker:

```bash
docker build -t brainseg .
docker run -p 8000:8000 -v "$PWD/best.pt:/app/best.pt" brainseg
```

### 5. Export to ONNX

```bash
python scripts/export_onnx.py --checkpoint best.pt --out model.onnx
```

The export script compares ONNX and PyTorch outputs on the same input and prints the maximum difference.

---

## Project Documents

| Document | Description |
|---|---|
| `docs/model_card.md` | Intended use, verified results, failure modes, and limitations |
| `docs/data_card.md` | Dataset source, patient-wise split, and preprocessing |
| `results/results.json` | Machine readable metrics for both models |
| `results/failure_cases.csv` | Worst held-out tumor slices |
| `configs/base.yaml` | Vanilla U-Net training configuration |
| `configs/attention.yaml` | Attention U-Net training configuration |

---

## Limitations

- Single FLAIR slice only. There is no 3D context and no other MRI sequences such as T1, T1ce, or T2.
- The dataset is small at 110 patients, so scores vary a lot between patients and may not generalise across scanners, protocols, tumor types, or populations.
- Small tumors are sometimes missed completely, and false positives appear on about 9 percent of tumor-free slices.

---

## Responsible Use

This project is for learning and portfolio demonstration only. It is not a clinical diagnostic system and should not be used for medical decision-making.

---

## Author

**Rudraksh Chugh**

- GitHub: [github.com/RudrakshChugh](https://github.com/RudrakshChugh)
- LinkedIn: [linkedin.com/in/Rudraksh-chugh](https://www.linkedin.com/in/Rudraksh-chugh)
- Live demo: [Hugging Face Space](https://huggingface.co/spaces/RudrakshChugh/brain-tumor-segmentation)

Licensed under the MIT License. See `LICENSE` for details.
