# Data Card

## Dataset
LGG MRI Segmentation (Mateusz Buda, Kaggle), derived from lower-grade glioma cases with FLAIR abnormality masks.

## Composition
110 patients and 3,929 slices. Tumour-positive slices: 1,373. Tumour-free slices: 2,556. The Kaggle copy contains duplicated slice folders; the loader dedupes by patient and slice filename.

## Split protocol
Deterministic patient-wise split, seed 42. Train 78 patients, validation 16, test 16. Slice-level splitting is deliberately avoided because slices from one patient are highly correlated and would leak information.

## Risks
Class imbalance from many empty slices, annotation variability, single-sequence input, and limited demographic/scanner diversity. Do not use for diagnosis.
