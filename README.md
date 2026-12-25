# Brain Tumour Segmentation with PyTorch

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/RudrakshChugh/brain-tumor-segmentation) · **API:** FastAPI + Docker · **Export:** ONNX

Single-slice FLAIR abnormality segmentation for lower-grade glioma MRI, rebuilt in PyTorch with a strict patient-wise evaluation protocol, honest held-out metrics, and a deployable inference stack.

> Research and education only. This is not a medical device and must not be used for diagnosis or clinical decisions.

![Training curves](assets/training_curves.png)

## Highlights

- Strict **patient-wise split**: no patient appears in train, validation, and test. Slice-level splitting leaks information and inflates Dice; this project avoids it.
- Held-out evaluation on unseen patients with Dice, IoU, sensitivity, precision, HD95, per-patient Dice, and false positives on tumour-free slices.
- Model comparison under the same split and seed: vanilla U-Net vs attention U-Net.
- Production-style inference: CLI, FastAPI service, Docker image, ONNX export with parity check, and a live Gradio demo.
- Reproducible training config, fixed seed, unit tests, and CI.

## Results

Held-out test set: 16 patients, 540 slices.

| Model | Dice | IoU | Sensitivity | Precision | HD95 | Mean patient Dice |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla U-Net | 0.651 | 0.557 | 0.794 | 0.692 | 13.20 | 0.630 |
| **Attention U-Net** | **0.668** | **0.586** | **0.807** | **0.713** | **10.59** | 0.630 |

Attention U-Net was selected for deployment: best validation Dice 0.591 at epoch 40 (early stopping at 52 epochs), versus vanilla U-Net 0.553 at epoch 59. Tumour-slice-only Dice at threshold 0.5 was 0.782 for attention. Empty tumour-free slices with false positives: attention 33/348, vanilla 23/348. Empty ground-truth slices are never scored as perfect predictions; both-empty slices are excluded and false-positive empty slices score 0.

## Dataset

LGG MRI Segmentation: 110 patients, 3,929 FLAIR slices (1,373 tumour-positive, 2,556 tumour-free).

| Split | Patients | Slices |
|---|---:|---:|
| Train | 78 | 2,845 |
| Validation | 16 | 544 |
| Test | 16 | 540 |

## Method

- Input: one FLAIR slice, resized to 256×256, per-slice percentile normalisation.
- Models: U-Net with GroupNorm and SiLU; attention variant adds attention gates on skip connections.
- Loss: Dice + weighted binary cross-entropy (positive class weight 10), with tumour slices oversampled 3x to prevent empty-mask collapse on the 65% tumour-free slices.
- Optimiser: AdamW with cosine schedule, mixed precision, early stopping on validation Dice.
- Augmentation: flips, 90-degree rotations, intensity jitter.

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest tests -q
python scripts/predict.py --checkpoint best.pt --image slice.tif --out outputs/prediction
```

## Train

```bash
python scripts/train.py --config configs/base.yaml
python scripts/train.py --config configs/attention.yaml
python scripts/evaluate.py --checkpoint /kaggle/working/baseline-run/best.pt --out outputs/test
```

## Serve

```bash
pip install -r requirements-api.txt
MODEL_PATH=best.pt uvicorn app.main:app --reload
```

Docker:

```bash
docker build -t brainseg .
docker run -p 8000:8000 -v "$PWD/best.pt:/app/best.pt" brainseg
```

ONNX export with parity verification:

```bash
python scripts/export_onnx.py --checkpoint best.pt --out model.onnx
```

## Deployment verified

- Attention U-Net checkpoint: 7,893,269 parameters.
- ONNX export parity vs PyTorch: max abs diff 1.34e-05.
- CPU inference: about 264 ms per 256x256 slice on the development laptop.
- FastAPI smoke test: `/health` ok, `/predict` returned 200 with overlay and disclaimer.

## Repository structure

```text
configs/        Training configs
src/brainseg/   Data, model, training, evaluation, inference
scripts/        Train, evaluate, predict, export entry points
app/            FastAPI service
demo/           Gradio demo for Hugging Face Spaces
tests/          Unit tests
docs/           Model card and data card
```

## Failure cases

Worst held-out tumour slices are listed in `results/failure_cases.csv`. The dominant failure is completely missed small tumours (predicted mask empty), plus false positives on 33 of 348 tumour-free slices. Per-slice metrics for all 540 test slices are in `results/raw/attention_test_per_slice.csv`.

## Limitations

Single FLAIR slice only, no 3D context or other MRI sequences, small patient count, and dataset-specific intensity patterns. Results may not generalise across scanners, protocols, tumour types, or populations.

## Author

Rudraksh Chugh · [GitHub](https://github.com/RudrakshChugh) · [LinkedIn](https://www.linkedin.com/in/Rudraksh-chugh)
