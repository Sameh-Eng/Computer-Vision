"""Entry point for Motion & Segmentation Toolkit (CSE381 Milestone 4: Labs 12-13)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import compute_iou_and_dice, run_motion_toolkit, segment_four_methods
from src.utils import generate_motion_sequence, generate_segmentation_benchmark, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    print("[1/3] Running Lucas-Kanade Pyramidal Optical Flow & MOG2 Vehicle Counter...")
    warmup, frames, gt_cross = generate_motion_sequence(SAMPLE_DIR, n_frames=22)
    mot = run_motion_toolkit(warmup, frames, gt_cross)

    print("[2/3] Evaluating 4 Segmentation Algorithms (Otsu, K-Means, Watershed, GrabCut) by IoU & Dice...")
    seg_data = generate_segmentation_benchmark(SAMPLE_DIR)
    methods = ["Otsu Threshold", "K-Means (K=3)", "Marker Watershed", "GrabCut GMM"]
    iou_scores = {m: [] for m in methods}
    dice_scores = {m: [] for m in methods}
    first_preds = {}

    for idx, (name, img, gt_mask) in enumerate(seg_data):
        preds = segment_four_methods(img)
        if idx == 0:
            first_preds = preds
        for m in methods:
            iou, dice = compute_iou_and_dice(preds[m], gt_mask)
            iou_scores[m].append(iou * 100.0)
            dice_scores[m].append(dice * 100.0)

    print("[3/3] Exporting animated motion/segmentation demo.gif & quantitative evaluation figure...")
    save_animated_gif(mot.hud_frames, ASSETS_DIR / "demo.gif", duration_ms=170)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=140)
    axes[0, 0].imshow(cv2.cvtColor(mot.hud_frames[12][:, :560], cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"LK Flow + MOG2 Counter ({mot.mog2_counted}/{mot.gt_crossings} crossings)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(seg_data[0][1], cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("Segmentation Benchmark Input + Shaded BG")
    axes[0, 1].axis("off")

    # Side-by-side mask strip: GT vs Otsu vs Watershed vs GrabCut
    strip = np.hstack([
        seg_data[0][2] * 255,
        first_preds["Otsu Threshold"] * 255,
        first_preds["Marker Watershed"] * 255,
        first_preds["GrabCut GMM"] * 255,
    ])
    axes[0, 2].imshow(strip, cmap="gray")
    axes[0, 2].set_title("Masks: GT | Otsu | Watershed | GrabCut")
    axes[0, 2].axis("off")

    mean_ious = [float(np.mean(iou_scores[m])) for m in methods]
    mean_dices = [float(np.mean(dice_scores[m])) for m in methods]
    x = np.arange(len(methods))
    ax_b = axes[1, 0]
    b1 = ax_b.bar(x - 0.17, mean_ious, width=0.34, color="#2563eb", label="Mean IoU (%)")
    b2 = ax_b.bar(x + 0.17, mean_dices, width=0.34, color="#16a34a", label="Mean Dice (%)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(methods, rotation=15, fontsize=8.5)
    ax_b.set_ylim(0, 112)
    ax_b.set_ylabel("Score (%)")
    ax_b.set_title("Lab 13 Quantitative Benchmark: IoU & Dice")
    ax_b.legend(fontsize=8.5)
    for b in list(b1) + list(b2):
        ax_b.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", fontsize=7.5)

    # Per-scene IoU heatmap table
    mat = np.array([iou_scores[m] for m in methods])
    im = axes[1, 1].imshow(mat, cmap="YlGnBu", vmin=60, vmax=100, aspect="auto")
    axes[1, 1].set_yticks(range(len(methods)))
    axes[1, 1].set_yticklabels(methods, fontsize=8.5)
    axes[1, 1].set_xticks(range(len(seg_data)))
    axes[1, 1].set_xticklabels([f"S{i+1}" for i in range(len(seg_data))], fontsize=8.5)
    axes[1, 1].set_title("Per-Scene IoU (%) Breakdown")
    for r in range(len(methods)):
        for c in range(len(seg_data)):
            axes[1, 1].text(c, r, f"{mat[r, c]:.1f}", ha="center", va="center", fontsize=8)

    axes[1, 2].imshow(cv2.cvtColor(mot.hud_frames[12][:, 560:], cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title("MOG2 Morphological Foreground Mask")
    axes[1, 2].axis("off")

    fig.suptitle("Motion & Segmentation Toolkit — Optical Flow, MOG2 & Quantitative IoU/Dice Suite", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== MOTION & SEGMENTATION TOOLKIT METRICS ===")
    print(f"Lucas-Kanade Active Flow Tracks : {mot.active_tracks_mean:.1f} pts/frame | Mean Displacement: {mot.mean_flow_speed_px:.2f} px/frame")
    print(f"MOG2 Morphological Counter      : {mot.mog2_counted} / {mot.gt_crossings} tripwire vehicle crossings ({100.0 * mot.mog2_counted / max(1, mot.gt_crossings):.1f}%)")
    print("\nSegmentation Quantitative Table (5 Multi-Object Benchmark Scenes):")
    for m, miou, mdice in zip(methods, mean_ious, mean_dices):
        print(f"  - {m:<18} | Mean IoU: {miou:6.2f}% | Mean Dice: {mdice:6.2f}%")


if __name__ == "__main__":
    main()
