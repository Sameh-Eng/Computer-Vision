"""Entry point for Egyptian Currency Coin Counter & Sorter (CSE381 Project #4)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.pipeline import (
    ScenePrediction,
    annotate_scene_prediction,
    evaluate_predictions,
    process_coin_scene,
)
from src.utils import GroundTruthScene, generate_sample_coin_dataset


BASE_DIR = Path(__file__).resolve().parent


def _add_stage_banner(frame_bgr: np.ndarray, title: str, subtitle: str) -> Image.Image:
    """Add a clean bottom caption strip and convert BGR frame to RGB PIL Image."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    bar = vis.copy()
    cv2.rectangle(bar, (0, h - 54), (w, h), (20, 26, 34), -1)
    cv2.addWeighted(bar, 0.88, vis, 0.12, 0, vis)

    cv2.putText(
        vis, title, (16, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (80, 220, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        vis, subtitle, (16, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (225, 232, 238), 1, cv2.LINE_AA
    )
    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def build_demo_gif(
    images_bgr: List[np.ndarray],
    predictions: List[ScenePrediction],
    gt_scenes: List[GroundTruthScene],
    out_gif: Path,
) -> None:
    """Create multi-frame animated GIF walking through pipeline stages and all 3 scenes."""
    frames: List[Image.Image] = []
    img0 = images_bgr[0]
    pred0 = predictions[0]

    # Frame 1: Raw input photo
    frames.append(
        _add_stage_banner(
            img0,
            "Stage 1/4: Raw Overhead Capture (scene_01)",
            "In-frame 30.0 mm reference square + scattered Egyptian coins (1 EGP, 50pt, 25pt)",
        )
    )

    # Frame 2: Reference contour + Gaussian blurred Hough space
    stage2 = cv2.cvtColor(pred0.blurred_gray, cv2.COLOR_GRAY2BGR)
    cv2.polylines(stage2, [pred0.ref_box.astype(np.int32)], True, (0, 215, 255), 3, cv2.LINE_AA)
    for c in pred0.coins:
        cv2.circle(
            stage2,
            (int(round(c.cx)), int(round(c.cy))),
            int(round(c.radius_px)),
            (180, 255, 120),
            2,
            cv2.LINE_AA,
        )
    frames.append(
        _add_stage_banner(
            stage2,
            f"Stage 2/4: Reference Calibration ({pred0.mm_per_pixel:.4f} mm/px) + HoughCircles",
            "Reference square masked out -> Gaussian blur -> scale-adaptive HoughCircles + rim fit",
        )
    )

    # Frame 3: Concentric Radial HSV Core / Ring / Hole texture inspection
    stage3 = img0.copy()
    for c in pred0.coins:
        cx_i, cy_i = int(round(c.cx)), int(round(c.cy))
        r = c.radius_px
        cv2.circle(stage3, (cx_i, cy_i), max(2, int(round(0.16 * r))), (255, 80, 255), 2, cv2.LINE_AA)
        cv2.circle(stage3, (cx_i, cy_i), int(round(0.54 * r)), (0, 195, 255), 2, cv2.LINE_AA)
        cv2.circle(stage3, (cx_i, cy_i), int(round(0.87 * r)), (60, 230, 80), 2, cv2.LINE_AA)
    frames.append(
        _add_stage_banner(
            stage3,
            "Stage 3/4: Radial Core / Ring HSV & Central-Hole Texture Check",
            "Magenta: hole zone (25pt) | Gold: brass core (1 EGP/50pt) | Green: outer ring",
        )
    )

    # Frames 4-6: Final classified results across all 3 sample arrangements
    for idx, (img, pred, gt) in enumerate(zip(images_bgr, predictions, gt_scenes), start=1):
        ann = annotate_scene_prediction(img, pred)
        frames.append(
            _add_stage_banner(
                ann,
                f"Stage 4/4: Classified Output — Scene {idx}/{len(images_bgr)}",
                f"Predicted: {pred.predicted_total_egp:.2f} EGP ({len(pred.coins)} coins) | "
                f"Ground Truth: {gt.total_egp:.2f} EGP ({len(gt.coins)} coins)",
            )
        )

    # Resize slightly for crisp, compact GitHub portfolio GIF
    target_size = (800, 600)
    paletted = [
        f.resize(target_size, Image.Resampling.LANCZOS).quantize(
            colors=256, method=Image.Quantize.MEDIANCUT
        )
        for f in frames
    ]
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    paletted[0].save(
        str(out_gif),
        save_all=True,
        append_images=paletted[1:],
        duration=[1300, 1400, 1500, 1600, 1600, 1800],
        loop=0,
        optimize=True,
    )


def build_result_summary(
    images_bgr: List[np.ndarray],
    predictions: List[ScenePrediction],
    metrics: dict,
    out_png: Path,
) -> None:
    """Create a 4-panel publication summary figure with detections and feature space."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=140)
    fig.patch.set_facecolor("#F7F9FB")

    for idx in range(3):
        ax = axes[idx // 2, idx % 2]
        ann_rgb = cv2.cvtColor(
            annotate_scene_prediction(images_bgr[idx], predictions[idx]), cv2.COLOR_BGR2RGB
        )
        ax.imshow(ann_rgb)
        row = metrics["per_scene"][idx]
        ax.set_title(
            f"{row['scene']} — Exact: {row['gt_egp']:.2f} EGP | Pred: {row['pred_egp']:.2f} EGP",
            fontsize=11,
            fontweight="bold",
            color="#1B2631",
            pad=8,
        )
        ax.axis("off")

    # Panel 4: Physical Diameter vs Bimetallic Core-Ring HSV Saturation Delta
    ax4 = axes[1, 1]
    ax4.set_facecolor("#FFFFFF")
    style_map = {
        "1EGP": ("#239B56", "o", "1 EGP (Bimetallic: Brass Core / Silver Ring)"),
        "50pt": ("#D68910", "s", "50 Piastres (Solid Golden Brass)"),
        "25pt": ("#2874A6", "^", "25 Piastres (Holed Silver Steel)"),
    }

    for denom, (col, marker, label) in style_map.items():
        d_vals = [
            c.diameter_mm
            for p in predictions
            for c in p.coins
            if c.denom_hybrid == denom
        ]
        delta_vals = [
            c.sat_core - c.sat_ring
            for p in predictions
            for c in p.coins
            if c.denom_hybrid == denom
        ]
        ax4.scatter(
            d_vals,
            delta_vals,
            c=col,
            marker=marker,
            s=95,
            alpha=0.9,
            edgecolors="#1C2833",
            linewidths=0.8,
            label=label,
        )

    for nom_d, txt in [(21.0, "25pt (21.0mm)"), (23.5, "50pt (23.5mm)"), (25.0, "1EGP (25.0mm)")]:
        ax4.axvline(nom_d, color="#ABB2B9", linestyle="--", linewidth=1.0, zorder=1)
        ax4.text(nom_d + 0.08, -28, txt, fontsize=8.5, color="#566573", rotation=90)

    ax4.axhline(45.0, color="#239B56", linestyle=":", linewidth=1.1)
    ax4.set_xlim(19.8, 26.2)
    ax4.set_ylim(-35, 195)
    ax4.set_xlabel("Calibrated Physical Diameter (mm)", fontsize=10.5, fontweight="bold")
    ax4.set_ylabel("HSV Core - Ring Saturation (S_core - S_ring)", fontsize=10.5, fontweight="bold")
    ax4.set_title(
        "Hybrid Decision Space: Physical Diameter + Radial HSV Signature",
        fontsize=11,
        fontweight="bold",
        color="#1B2631",
    )
    ax4.grid(True, linestyle=":", alpha=0.5)
    ax4.legend(loc="upper left", fontsize=8.8, framealpha=0.95)

    metrics_box = (
        f"Detection F1: {metrics['f1']:.3f} ({metrics['tp']}/{metrics['total_gt_coins']} coins)\n"
        f"Hybrid Denom Acc: {metrics['hybrid_accuracy_pct']:.1f}% "
        f"(Size-only: {metrics['size_only_accuracy_pct']:.1f}%)\n"
        f"Diameter MAE: {metrics['diameter_mae_mm']:.3f} mm | Scale Err: {metrics['scale_error_pct']:.2f}%\n"
        f"Total Value: Pred {metrics['total_pred_egp']:.2f} EGP vs Exact {metrics['total_gt_egp']:.2f} EGP"
    )
    ax4.text(
        0.98,
        0.04,
        metrics_box,
        transform=ax4.transAxes,
        fontsize=9.0,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#EBF5FB", edgecolor="#2E86C1", lw=1.2),
    )

    fig.suptitle(
        "Egyptian Currency Coin Counter & Sorter — Calibrated HoughCircles & Radial HSV Verification",
        fontsize=14,
        fontweight="bold",
        color="#17202A",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=140)
    plt.close(fig)


def main() -> None:
    sample_dir = BASE_DIR / "assets" / "sample_input"
    assets_dir = BASE_DIR / "assets"

    print("[1/4] Generating 3 calibrated overhead Egyptian coin arrangements...")
    gt_scenes = generate_sample_coin_dataset(sample_dir)

    images_bgr: List[np.ndarray] = []
    predictions: List[ScenePrediction] = []

    print("[2/4] Running reference calibration, HoughCircles, and radial HSV sorting...")
    for gt in gt_scenes:
        img = cv2.imread(str(gt.image_path))
        if img is None:
            raise FileNotFoundError(f"Failed to read {gt.image_path}")
        pred = process_coin_scene(img, scene_name=gt.name)
        images_bgr.append(img)
        predictions.append(pred)

    print("[3/4] Evaluating detection, physical sizing, and EGP totals...")
    metrics = evaluate_predictions(gt_scenes, predictions)

    for row in metrics["per_scene"]:
        print(
            f"  - {row['scene']}: Coins {row['pred_count']}/{row['gt_count']} | "
            f"Scale {row['mm_per_px_pred']:.4f} vs {row['mm_per_px_gt']:.4f} mm/px | "
            f"Value {row['pred_egp']:.2f} EGP (Exact: {row['gt_egp']:.2f} EGP)"
        )

    print(
        f"  => Overall F1: {metrics['f1']:.4f} | "
        f"Hybrid Acc: {metrics['hybrid_accuracy_pct']:.1f}% | "
        f"Diameter MAE: {metrics['diameter_mae_mm']:.3f} mm | "
        f"Total Value: {metrics['total_pred_egp']:.2f} / {metrics['total_gt_egp']:.2f} EGP"
    )

    print("[4/4] Exporting assets/demo.gif and assets/result_summary.png...")
    build_demo_gif(images_bgr, predictions, gt_scenes, assets_dir / "demo.gif")
    build_result_summary(images_bgr, predictions, metrics, assets_dir / "result_summary.png")
    print("Done.")


if __name__ == "__main__":
    main()
