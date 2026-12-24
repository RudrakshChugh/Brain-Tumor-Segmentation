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
