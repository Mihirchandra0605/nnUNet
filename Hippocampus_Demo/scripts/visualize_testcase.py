
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

# --------------------------------------------------
# 1. Select test case
# --------------------------------------------------

case = "hippocampus_063"

raw_dir = Path(os.environ["nnUNet_raw"]) / "Dataset004_Hippocampus"

image_path = (
    raw_dir / "imagesTs" / f"{case}_0000.nii.gz"
)

pred_path = (
    Path(os.environ["nnUNet_results"])
    / "Dataset004_Hippocampus"
    / "inference_test_fold0"
    / f"{case}.nii.gz"
)

# --------------------------------------------------
# 2. Load MRI and prediction
# --------------------------------------------------

image_sitk = sitk.ReadImage(str(image_path))
pred_sitk = sitk.ReadImage(str(pred_path))

image = sitk.GetArrayFromImage(image_sitk)
pred = sitk.GetArrayFromImage(pred_sitk)

print("TEST CASE:", case)
print("MRI shape:", image.shape)
print("Prediction shape:", pred.shape)
print("Predicted labels:", np.unique(pred))

if image.shape != pred.shape:
    raise ValueError("MRI and prediction shapes do not match.")

if not (
    image_sitk.GetSize() == pred_sitk.GetSize()
    and np.allclose(image_sitk.GetSpacing(), pred_sitk.GetSpacing())
    and np.allclose(image_sitk.GetOrigin(), pred_sitk.GetOrigin())
    and np.allclose(image_sitk.GetDirection(), pred_sitk.GetDirection())
):
    raise ValueError("MRI and prediction geometries do not match.")

# --------------------------------------------------
# 3. Inspect predicted segmentation
# --------------------------------------------------

class_1_voxels = int(np.count_nonzero(pred == 1))
class_2_voxels = int(np.count_nonzero(pred == 2))
foreground_voxels = int(np.count_nonzero(pred))

print("\nPREDICTION SUMMARY")
print("------------------")
print("Class 1 voxels:", class_1_voxels)
print("Class 2 voxels:", class_2_voxels)
print("Total foreground voxels:", foreground_voxels)

# --------------------------------------------------
# 4. Select slice with maximum predicted foreground
# --------------------------------------------------

foreground_per_slice = np.count_nonzero(
    pred, axis=(1, 2)
)

slice_idx = int(np.argmax(foreground_per_slice))

print("\nSelected axial slice:", slice_idx)
print(
    "Predicted foreground voxels on slice:",
    foreground_per_slice[slice_idx]
)

img_slice = image[slice_idx]
pred_slice = pred[slice_idx]

# --------------------------------------------------
# 5. Prepare MRI intensity display
# --------------------------------------------------

nonzero = img_slice[
    np.isfinite(img_slice) & (img_slice != 0)
]

if nonzero.size == 0:
    nonzero = img_slice[np.isfinite(img_slice)]

if nonzero.size == 0:
    raise ValueError("No finite MRI intensities available.")

vmin, vmax = np.percentile(nonzero, [1, 99])

# --------------------------------------------------
# 6. Prepare segmentation colours
# --------------------------------------------------

# Class 1: Green
# Class 2: Orange

overlay_cmap = ListedColormap([
    "#00E676",
    "#FFAB00"
])

overlay_cmap.set_bad(alpha=0.0)

overlay_norm = BoundaryNorm(
    [0.5, 1.5, 2.5],
    overlay_cmap.N
)

mask_cmap = ListedColormap([
    "#151515",
    "#00E676",
    "#FFAB00"
])

mask_norm = BoundaryNorm(
    [-0.5, 0.5, 1.5, 2.5],
    mask_cmap.N
)

# Hide background label 0 in the overlay
overlay_mask = np.ma.masked_where(
    pred_slice == 0,
    pred_slice
)

# --------------------------------------------------
# 7. Visualize
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

# Panel 1: Original MRI
axes[0].imshow(
    img_slice,
    cmap="gray",
    vmin=vmin,
    vmax=vmax
)

axes[0].set_title("Original Test MRI")

# Panel 2: Predicted segmentation overlay
axes[1].imshow(
    img_slice,
    cmap="gray",
    vmin=vmin,
    vmax=vmax
)

axes[1].imshow(
    overlay_mask,
    cmap=overlay_cmap,
    norm=overlay_norm,
    alpha=0.75
)

axes[1].set_title("nnU-Net Prediction Overlay")

# Panel 3: Predicted mask alone
axes[2].imshow(
    pred_slice,
    cmap=mask_cmap,
    norm=mask_norm,
    interpolation="nearest"
)

axes[2].set_title("Predicted Segmentation Mask")

for ax in axes:
    ax.axis("off")

legend_items = [
    Patch(facecolor="#00E676", label="Class 1"),
    Patch(facecolor="#FFAB00", label="Class 2")
]

fig.legend(
    handles=legend_items,
    loc="lower center",
    ncol=2,
    bbox_to_anchor=(0.5, -0.01)
)

fig.suptitle(
    f"nnU-Net Test Inference - {case} (Fold 0)\n"
    "Unseen test case | Ground truth unavailable",
    fontsize=14
)

plt.tight_layout(rect=[0, 0.09, 1, 0.88])


# --------------------------------------------------
# 8. Save result
# --------------------------------------------------

script_dir = Path(__file__).resolve().parent
results_dir = script_dir.parent / "results"

# Create results directory if it doesn't exist
results_dir.mkdir(parents=True, exist_ok=True)

output_path = results_dir / f"{case}_test_visualization.png"

plt.savefig(
    output_path,
    dpi=250,
    bbox_inches="tight"
)

print("\nVisualization saved to:")
print(output_path.resolve())

plt.show()
