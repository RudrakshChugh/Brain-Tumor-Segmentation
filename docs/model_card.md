# Model Card

## Model
PyTorch U-Net variants for single-slice FLAIR abnormality segmentation in lower-grade glioma MRI.

## Intended use
Research and education only. This is not a medical device, not a diagnostic tool, and must not be used for clinical decisions.

## Training data
LGG MRI Segmentation dataset: 110 patients, 3,929 FLAIR slices. Strict patient-wise split with seed 42: train 78 patients / 2,845 slices, validation 16 / 544, test 16 / 540. No patient appears in more than one split.

## Evaluation
Held-out test patients only. Report Dice, IoU, sensitivity, precision, HD95, mean per-patient Dice, and false positives on tumour-free slices. Empty ground-truth slices are not scored as perfect Dice.

## Limitations
Single FLAIR slice only, no 3D context, no other MRI sequences, small patient count, and dataset-specific intensity patterns. Performance may not generalise to other scanners, protocols, tumour types, or populations.

## Results (held-out test patients, threshold 0.5)

| Model | Val Dice | Test Dice | IoU | Sensitivity | Precision | HD95 | Mean patient Dice | Empty-slice FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla U-Net | 0.553 | 0.651 | 0.557 | 0.794 | 0.692 | 13.20 | 0.630 | 23/348 |
| Attention U-Net (selected) | 0.591 | 0.668 | 0.586 | 0.807 | 0.713 | 10.59 | 0.630 | 33/348 |

Failure modes: small or faint tumours can be missed entirely on individual slices, and the attention model produces more false positives on tumour-free slices than the vanilla model.
