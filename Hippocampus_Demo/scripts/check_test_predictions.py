
import os
import csv
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

raw_dir = Path(os.environ["nnUNet_raw"]) / "Dataset004_Hippocampus"
test_images = raw_dir / "imagesTs"

test_predictions = (
    Path(os.environ["nnUNet_results"])
    / "Dataset004_Hippocampus"
    / "inference_test_fold0"
)

# --------------------------------------------------
# 2. Inspect each prediction
# --------------------------------------------------

records = []
invalid_cases = []
empty_cases = []
geometry_mismatches = []

prediction_files = sorted(test_predictions.glob("*.nii.gz"))

for pred_path in prediction_files:

    case = pred_path.name.replace(".nii.gz", "")
    image_path = test_images / f"{case}_0000.nii.gz"

    if not image_path.exists():
        invalid_cases.append((case, "Original MRI missing"))
        continue

    image = sitk.ReadImage(str(image_path))
    prediction = sitk.ReadImage(str(pred_path))

    pred_array = sitk.GetArrayFromImage(prediction)

    unique_labels = np.unique(pred_array)
    foreground_voxels = int(np.count_nonzero(pred_array))

    class_1_voxels = int(np.count_nonzero(pred_array == 1))
    class_2_voxels = int(np.count_nonzero(pred_array == 2))

    # Validate label values
    valid_labels = set(unique_labels.tolist()).issubset({0, 1, 2})

    if not valid_labels:
        invalid_cases.append(
            (case, f"Unexpected labels: {unique_labels.tolist()}")
        )

    # Validate image geometry
    geometry_ok = (
        image.GetSize() == prediction.GetSize()
        and np.allclose(image.GetSpacing(), prediction.GetSpacing())
        and np.allclose(image.GetOrigin(), prediction.GetOrigin())
        and np.allclose(image.GetDirection(), prediction.GetDirection())
    )

    if not geometry_ok:
        geometry_mismatches.append(case)

    if foreground_voxels == 0:
        empty_cases.append(case)

    records.append({
        "case": case,
        "array_shape": str(pred_array.shape),
        "labels": str(unique_labels.tolist()),
        "foreground_voxels": foreground_voxels,
        "class_1_voxels": class_1_voxels,
        "class_2_voxels": class_2_voxels,
        "geometry_match": geometry_ok,
        "valid_labels": valid_labels
    })

# --------------------------------------------------
# 3. Save detailed report
# --------------------------------------------------

report_path = test_predictions / "test_prediction_qc.csv"

if records:
    with open(report_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

# --------------------------------------------------
# 4. Print summary
# --------------------------------------------------

print("\nTEST PREDICTION QUALITY CHECK")
print("=" * 40)

print("Prediction files:", len(prediction_files))
print("Successfully inspected:", len(records))
print("Cases with invalid labels:", len(invalid_cases))
print("Empty predictions:", len(empty_cases))
print("Geometry mismatches:", len(geometry_mismatches))

if invalid_cases:
    print("\nInvalid cases:", invalid_cases)

if empty_cases:
    print("\nEmpty cases:", empty_cases)

if geometry_mismatches:
    print("\nGeometry mismatches:", geometry_mismatches)

print("\nQC report saved to:")
print(report_path)

if records and not invalid_cases and not geometry_mismatches:
    print("\nAll inspected predictions passed label and geometry checks.")
