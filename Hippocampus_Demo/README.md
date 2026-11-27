# nnU-Net v2 — Hippocampus Segmentation Demonstration

## Overview

This folder documents a practical implementation and demonstration of the nnU-Net v2 medical image segmentation pipeline using the Hippocampus dataset from the Medical Segmentation Decathlon (MSD).

The work covers dataset preparation, automatic fingerprinting and planning, preprocessing, model training, validation, test inference, quantitative evaluation, and visualization.

The original nnU-Net framework is maintained by [MIC-DKFZ](https://github.com/MIC-DKFZ/nnUNet). This repository is a fork with additional Hippocampus experiment scripts and results.

## Dataset

- Dataset: Medical Segmentation Decathlon — Hippocampus
- nnU-Net dataset identifier: Dataset004_Hippocampus
- Training images: 260
- Training labels: 260
- Test images: 130
- Segmentation classes: Background (0), Class 1, Class 2

The test set does not include publicly available ground-truth labels in this dataset distribution.

## Experimental Configuration

| Setting | Value |
|---|---|
| Framework | nnU-Net v2 |
| nnU-Net version | 2.9.0 |
| Dataset ID | 4 |
| Configuration | 3D Full Resolution |
| Fold | 0 |
| Training epochs | 1,000 |
| Hardware | NVIDIA GeForce RTX 4050 Laptop GPU |
| PyTorch | 2.8.0+cu128 |

Only Fold 0 was trained for this demonstration. The experiment is not a complete five-fold cross-validation study.

## Pipeline

### 1. Dataset preparation

The MSD Hippocampus dataset was converted into the nnU-Net v2 dataset structure and its metadata and file organisation were checked.

### 2. Fingerprinting and automatic planning

Dataset fingerprint extraction and integrity verification were performed using:

```bash
nnUNetv2_plan_and_preprocess -d 4 --verify_dataset_integrity
```

nnU-Net generated its plans and preprocessing configurations automatically.

### 3. Model training

The 3D full-resolution configuration was trained using Fold 0:

```bash
nnUNetv2_train 4 3d_fullres 0 -device cuda
```

The Fold 0 split consisted of 208 training cases and 52 held-out validation cases.

### 4. Validation inference and evaluation

Validation inference was performed as part of the nnU-Net training workflow.

The resulting predictions were compared against the available validation ground truth.

**Mean foreground Dice across 52 validation cases: 89.33%**

| Class | Dice | IoU |
|---|---:|---:|
| Class 1 | 90.18% | 82.37% |
| Class 2 | 88.48% | 79.61% |
| Mean foreground | 89.33% | 80.99% |

For the representative case `hippocampus_017`, the mean foreground Dice was 90.29%.

### 5. Test inference

The final Fold 0 checkpoint was used to generate predictions for all 130 unlabelled test images.

The predictions were exported as NIfTI segmentation volumes.

Since test ground truth was unavailable, no test Dice or IoU score is reported.

### 6. Test prediction quality checks

All 130 exported predictions were inspected.

| Quality check | Result |
|---|---:|
| Predictions generated | 130 / 130 |
| Missing predictions | 0 |
| Invalid label cases | 0 |
| Empty predictions | 0 |
| Geometry mismatches | 0 |

These are technical consistency checks, not measurements of anatomical accuracy.

## Visual Results

The `results/` directory contains representative validation and test segmentation visualizations.

The validation examples show the original MRI, ground-truth segmentation, model prediction, and overlap comparison.

The test examples show the original MRI, predicted segmentation overlay, and predicted mask. No ground-truth comparison is possible for the unlabelled test set.

## Reproduction Scripts

The `scripts/` directory contains:

- `visualize_validationcase.py` — visualizes a labelled validation case and calculates its case-level Dice.
- `visualize_testcase.py` — visualizes a test MRI and its predicted segmentation.
- `check_test_predictions.py` — checks test prediction labels, geometry, and empty outputs.

The scripts require a configured nnU-Net v2 environment, the Hippocampus dataset, and the corresponding prediction files.

Configure the nnU-Net environment variables (`nnUNet_raw`, `nnUNet_preprocessed`, and `nnUNet_results`) before running the scripts.

## Limitations

- Only Fold 0 was trained.
- The reported Dice and IoU results are validation metrics, not test metrics.
- Test ground-truth annotations were unavailable locally.
- Visual inspection and technical QC do not establish test-set segmentation accuracy.
- Model checkpoints, MRI data, preprocessed data, and generated NIfTI predictions are not included in this repository.

## Acknowledgements

This demonstration uses the open-source [nnU-Net framework](https://github.com/MIC-DKFZ/nnUNet) and the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) Hippocampus dataset.