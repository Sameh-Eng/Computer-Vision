"""Entry point for Cairo Junction Vehicle Counter & Classifier (CSE381 Project #16)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from src.pipeline import (
    JunctionAnalyzer,
    evaluate_speed_and_counts,
    save_result_summary,
    train_crop_classifier,
)
from src.utils import (
    CLASS_NAMES,
    generate_crop_dataset,
    generate_junction_sequence,
    save_animated_gif,
)

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    t0 = time.perf_counter()
    assets_dir = BASE_DIR / "assets"
    sample_dir = assets_dir / "sample_input"
    sample_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Generating labeled 4-class Cairo vehicle crop dataset...")
    x_train, y_train, x_val, y_val = generate_crop_dataset(
        n_per_class_train=120, n_per_class_val=35, crop_size=48, seed=42
    )

    print("[2/4] Training PyTorch VehicleCropCNN classifier on CPU...")
    model, cnn_metrics = train_crop_classifier(
        x_train, y_train, x_val, y_val, epochs=18, batch_size=32, lr=2.5e-3, seed=42
    )
    print(f"      Crop CNN Validation Accuracy: {cnn_metrics['val_accuracy_pct']:.2f}%")

    print("[3/4] Synthesizing 28-frame multi-lane Cairo junction video & running MOG2 + Homography tracker...")
    warmup_frames, video_frames, sim_vehicles, gt_counts = generate_junction_sequence(
        n_frames=28, n_warmup=10, seed=101
    )

    # Save representative raw sample input frames + crop montage
    for sample_idx in (0, 9, 18, 25):
        cv2.imwrite(str(sample_dir / f"junction_frame_{sample_idx:02d}.png"), video_frames[sample_idx])

    crop_strip = []
    for cls_id in range(4):
        idx = int(np.where(y_val == cls_id)[0][0])
        rgb = (x_val[idx].transpose(1, 2, 0) * 255.0).astype(np.uint8)
        crop_strip.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(sample_dir / "vehicle_class_crops.png"), np.hstack(crop_strip))

    analyzer = JunctionAnalyzer(classifier=model, crop_size=48)
    analyzer.warmup(warmup_frames)

    hud_frames = []
    fg_masks = []
    for idx, frame in enumerate(video_frames):
        hud, fg = analyzer.step(idx, frame)
        hud_frames.append(hud)
        fg_masks.append(fg)

    eval_metrics = evaluate_speed_and_counts(analyzer, sim_vehicles, gt_counts)

    print("[4/4] Saving animated demo.gif and result_summary.png...")
    gif_path = assets_dir / "demo.gif"
    summary_path = assets_dir / "result_summary.png"
    save_animated_gif(hud_frames, gif_path, duration_ms=115)
    save_result_summary(hud_frames[11], fg_masks[11], cnn_metrics, eval_metrics, summary_path)

    elapsed = time.perf_counter() - t0
    print("\n=== Cairo Junction Vehicle Counter & Classifier — Final Metrics ===")
    print(f"Vehicle Crop CNN Val Accuracy : {cnn_metrics['val_accuracy_pct']:.2f}%")
    print(f"Line-Crossing Count Accuracy  : {eval_metrics['count_accuracy_pct']:.2f}%")
    for c_idx, cname in enumerate(CLASS_NAMES):
        print(
            f"  - {cname:<14} GT: {eval_metrics['gt_counts'][c_idx]} | "
            f"Detected: {eval_metrics['pred_counts'][c_idx]}"
        )
    print(f"Calibrated Speed MAE (15 FPS) : {eval_metrics['mean_speed_mae_kmh']:.2f} km/h")
    print(f"Elapsed Runtime               : {elapsed:.2f}s")


if __name__ == "__main__":
    main()
