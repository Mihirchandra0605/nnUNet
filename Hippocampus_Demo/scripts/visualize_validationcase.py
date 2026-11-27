
import os
from pathlib import Path

import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# --------------------------------------------------
# 1. Define paths
# --------------------------------------------------

case = "hippocampus_107"

raw_dir = Path(os.environ["nnUNet_raw"]) / "Dataset004_Hippocampus"
results_dir = Path(os.environ["nnUNet_results"])

fold_dir = (
    results_dir
    / "Dataset004_Hippocampus"
    / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    / "fold_0"
)

image_path = raw_dir / "imagesTr" / f"{case}_0000.nii.gz"
gt_path = raw_dir / "labelsTr" / f"{case}.nii.gz"
pred_path = fold_dir / "validation" / f"{case}.nii.gz"

# --------------------------------------------------
# 2. Load NIfTI volumes
# --------------------------------------------------

image_sitk = sitk.ReadImage(str(image_path))
gt_sitk = sitk.ReadImage(str(gt_path))
pred_sitk = sitk.ReadImage(str(pred_path))

image = sitk.GetArrayFromImage(image_sitk)
gt = sitk.GetArrayFromImage(gt_sitk)
pred = sitk.GetArrayFromImage(pred_sitk)

print("Volume shapes:")
print("MRI:         ", image.shape)
print("Ground truth:", gt.shape)
print("Prediction:  ", pred.shape)

if not (image.shape == gt.shape == pred.shape):
    raise ValueError("Volume shapes do not match. Check image geometry.")

# --------------------------------------------------
# 3. Calculate case-level Dice scores
# --------------------------------------------------

def dice_score(ground_truth, prediction):
    intersection = np.logical_and(
        ground_truth, prediction
    ).sum()

    denominator = ground_truth.sum() + prediction.sum()

    if denominator == 0:
        return 1.0

    return 2.0 * intersection / denominator


class_dice = {}

for label in [1, 2]:
    class_dice[label] = dice_score(
        gt == label,
        pred == label
    )

mean_dice = np.mean(list(class_dice.values()))

print("\nCASE-LEVEL DICE SCORES")
print("----------------------")
print(f"Class 1 Dice: {class_dice[1]:.4f}")
print(f"Class 2 Dice: {class_dice[2]:.4f}")
print(f"Mean foreground Dice: {mean_dice:.4f}")
print(f"Mean foreground Dice (%): {mean_dice * 100:.2f}%")

# --------------------------------------------------
# 4. Select the slice with maximum GT foreground
# --------------------------------------------------

foreground_per_slice = np.count_nonzero(gt, axis=(1, 2))
slice_idx = int(np.argmax(foreground_per_slice))

print(f"\nSelected axial slice: {slice_idx}")
print(f"Ground-truth foreground voxels on slice: "
      f"{foreground_per_slice[slice_idx]}")

img_slice = image[slice_idx]
gt_slice = gt[slice_idx]
pred_slice = pred[slice_idx]

# --------------------------------------------------
# 5. Normalize MRI display intensity
# --------------------------------------------------

nonzero = img_slice[np.isfinite(img_slice) & (img_slice != 0)]

if nonzero.size == 0:
    nonzero = img_slice[np.isfinite(img_slice)]

vmin, vmax = np.percentile(nonzero, [1, 99])

# Label-specific colors
seg_cmap = ListedColormap([
    "none",
    "#00E676",  # Class 1
    "#FFAB00"   # Class 2
])

seg_norm = BoundaryNorm(
    [-0.5, 0.5, 1.5, 2.5],
    seg_cmap.N
)

# --------------------------------------------------
# 6. Create four-panel visualization
# --------------------------------------------------

fig, axes = plt.subplots(1, 4, figsize=(19, 5))

# Panel 1: Original MRI
axes[0].imshow(
    img_slice,
    cmap="gray",
    vmin=vmin,
    vmax=vmax
)
axes[0].set_title("Original MRI")

# Panel 2: Ground truth
axes[1].imshow(
    img_slice,
    cmap="gray",
    vmin=vmin,
    vmax=vmax
)
axes[1].imshow(
    gt_slice,
    cmap=seg_cmap,
    norm=seg_norm,
    alpha=0.7
)
axes[1].set_title("Ground Truth")

# Panel 3: nnU-Net prediction
axes[2].imshow(
    img_slice,
    cmap="gray",
    vmin=vmin,
    vmax=vmax
)
axes[2].imshow(
    pred_slice,
    cmap=seg_cmap,
    norm=seg_norm,
    alpha=0.7
)
axes[2].set_title("nnU-Net Prediction")

# Panel 4: Ground truth vs prediction contours
axes[3].imshow(
    img_slice,
    cmap="gray",
    vmin=vmin,
    vmax=vmax
)

if np.any(gt_slice > 0):
    axes[3].contour(
        gt_slice > 0,
        levels=[0.5],
        colors="lime",
        linewidths=1.5
    )

if np.any(pred_slice > 0):
    axes[3].contour(
        pred_slice > 0,
        levels=[0.5],
        colors="red",
        linestyles="dashed",
        linewidths=1.5
    )

axes[3].set_title("Ground Truth vs Prediction")

legend_items = [
    Patch(facecolor="#00E676", label="Class 1"),
    Patch(facecolor="#FFAB00", label="Class 2"),
    Line2D([0], [0], color="lime", label="GT boundary"),
    Line2D([0], [0], color="red", linestyle="--",
           label="Prediction boundary")
]

fig.legend(
    handles=legend_items,
    loc="lower center",
    ncol=4,
    bbox_to_anchor=(0.5, -0.02)
)

for ax in axes:
    ax.axis("off")

fig.suptitle(
    f"nnU-Net Hippocampus Segmentation - {case}\n"
    f"Case-level Mean Dice: {mean_dice:.4f}",
    fontsize=14
)

plt.tight_layout(rect=[0, 0.09, 1, 0.90])

# --------------------------------------------------
# 7. Save visualization
# --------------------------------------------------

script_dir = Path(__file__).resolve().parent
results_dir = script_dir.parent / "results"

# Create results directory if it doesn't exist
results_dir.mkdir(parents=True, exist_ok=True)

output_path = results_dir / f"{case}_visualization.png"

plt.savefig(
    output_path,
    dpi=250,
    bbox_inches="tight"
)

print(f"\nVisualization saved to:\n{output_path.resolve()}")

plt.show()
