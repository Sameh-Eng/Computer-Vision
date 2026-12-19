"""Entry point for Photogrammetric Fruit & Produce Sizer (CSE381 Tier 2 Project #8)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import inspect_produce_tray
from src.utils import generate_produce_trays, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    print("[1/3] Generating 3 angled calibrated produce trays (50x50mm fiducial card + tomatoes & dates)...")
    trays = generate_produce_trays(SAMPLE_DIR)

    print("[2/3] Running planar homography calibration, Otsu+GrabCut segmentation, mm sizing & ripeness grading...")
    results = [inspect_produce_tray(t) for t in trays]

    mean_mae_mm = float(np.mean([r.dim_mae_mm for r in results]))
    mean_mape = float(np.mean([r.dim_mape_pct for r in results]))
    mean_iou = float(np.mean([r.seg_iou_pct for r in results]))
    tot_items = sum(len(t.items) for t in trays)
    tot_grade_ok = sum(r.grade_matches for r in results)
    grade_acc = 100.0 * tot_grade_ok / tot_items

    print("[3/3] Exporting animated inspection demo.gif & result_summary.png...")
    gif_frames = []
    for t, r in zip(trays, results):
        left = cv2.resize(t.warped_bgr, (380, 260))
        right = cv2.resize(r.annotated_bgr, (380, 260))
        cv2.putText(left, f"Input: {t.name}", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 25, 30), 2)
        gif_frames.append(np.hstack([left, right]))
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=950)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=140)
    axes[0, 0].imshow(cv2.cvtColor(trays[0].warped_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Angled Camera Input (tray_01_tomato_grading)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(results[0].annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"Rectified Plane Sizing & Ripeness (MAE: {results[0].dim_mae_mm:.2f} mm)")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(cv2.cvtColor(results[1].annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f"Egyptian Dates Grading (IoU: {results[1].seg_iou_pct:.1f}%)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(cv2.cvtColor(results[2].annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f"Mixed Harvest Sizing (MAE: {results[2].dim_mae_mm:.2f} mm)")
    axes[1, 1].axis("off")

    fig.suptitle(
        f"Photogrammetric Fruit & Produce Sizer — Dim MAE: {mean_mae_mm:.2f} mm ({mean_mape:.2f}%) | Grade Acc: {grade_acc:.1f}%",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== PHOTOGRAMMETRIC FRUIT & PRODUCE SIZER METRICS ===")
    for t, r in zip(trays, results):
        print(f"  - {t.name:<24} | Seg IoU: {r.seg_iou_pct:5.2f}% | Dim MAE: {r.dim_mae_mm:.2f} mm ({r.dim_mape_pct:.2f}%) | Grade: {r.grade_matches}/{len(t.items)}")
    print(f"Overall Mean Dimension Error  : {mean_mae_mm:.2f} mm ({mean_mape:.2f}% MAPE)")
    print(f"Mean Otsu+GrabCut Seg IoU     : {mean_iou:.2f}%")
    print(f"Ripeness Grading Accuracy     : {grade_acc:.1f}% ({tot_grade_ok}/{tot_items})")


if __name__ == "__main__":
    main()
