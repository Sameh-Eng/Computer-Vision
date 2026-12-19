"""Entry point for Ring-Road Lane & Vehicle-Edge Detector (CSE381 Tier 1 Project #2)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import RingRoadLaneTracker
from src.utils import generate_dashcam_sequences, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/3] Synthesizing 24-frame Daytime & Nighttime Cairo Ring-Road dashcam clips...")
    day_frames, night_frames, gt_offsets_m = generate_dashcam_sequences(SAMPLE_DIR, n_frames=24)

    print("[2/3] Running explainable Canny + ROI + HoughLinesP + EMA tracker across Day & Night...")
    day_tracker = RingRoadLaneTracker(ema_alpha=0.50, departure_thresh_m=0.38)
    night_tracker = RingRoadLaneTracker(ema_alpha=0.45, departure_thresh_m=0.38)

    day_res = [day_tracker.process_frame(f, "DAY", i) for i, f in enumerate(day_frames)]
    night_res = [night_tracker.process_frame(f, "NIGHT", i) for i, f in enumerate(night_frames)]

    day_raw_rate = 100.0 * sum(r.both_lanes_raw for r in day_res) / len(day_res)
    day_ema_rate = 100.0 * sum(r.both_lanes_smoothed for r in day_res) / len(day_res)
    night_raw_rate = 100.0 * sum(r.both_lanes_raw for r in night_res) / len(night_res)
    night_ema_rate = 100.0 * sum(r.both_lanes_smoothed for r in night_res) / len(night_res)

    day_offsets = np.array([r.lateral_offset_m for r in day_res])
    night_offsets = np.array([r.lateral_offset_m for r in night_res])
    day_mae = float(np.mean(np.abs(day_offsets - gt_offsets_m)))
    night_mae = float(np.mean(np.abs(night_offsets - gt_offsets_m)))

    day_veh_rate = 100.0 * sum(r.vehicle_box is not None for r in day_res) / len(day_res)
    night_veh_rate = 100.0 * sum(r.vehicle_box is not None for r in night_res) / len(night_res)

    print("[3/3] Exporting side-by-side Day/Night demo.gif & result_summary.png...")
    dual_frames = [np.hstack([d.annotated_bgr, n.annotated_bgr]) for d, n in zip(day_res, night_res)]
    dual_resized = [cv2.resize(f, (880, 248), interpolation=cv2.INTER_AREA) for f in dual_frames]
    save_animated_gif(dual_resized, ASSETS_DIR / "demo.gif", duration_ms=170)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), dpi=140)
    axes[0, 0].imshow(cv2.cvtColor(day_res[1].annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Daytime Centered Frame (Corridor Green)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(night_res[6].annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("Nighttime Drift Frame (Departure Alert Active)")
    axes[0, 1].axis("off")

    t_idx = np.arange(len(gt_offsets_m))
    axes[1, 0].plot(t_idx, gt_offsets_m, "k--", lw=2.0, label="Ground Truth Offset (m)")
    axes[1, 0].plot(t_idx, day_offsets, "o-", color="#2563eb", ms=4, label=f"Day Estimated (MAE {day_mae:.2f}m)")
    axes[1, 0].plot(t_idx, night_offsets, "s-", color="#ea580c", ms=4, label=f"Night Estimated (MAE {night_mae:.2f}m)")
    axes[1, 0].axhline(0.38, color="#dc2626", ls=":", lw=1.4, label="Departure Threshold (+/-0.38m)")
    axes[1, 0].axhline(-0.38, color="#dc2626", ls=":", lw=1.4)
    axes[1, 0].set_xlabel("Frame Index")
    axes[1, 0].set_ylabel("Lateral Offset from Center (m)")
    axes[1, 0].set_title("Stretch Goal: Lateral Offset & Departure Warning Tracking")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    cats = ["Day Raw Hough", "Day + EMA", "Night Raw Hough", "Night + EMA", "Day Vehicle", "Night Vehicle"]
    vals = [day_raw_rate, day_ema_rate, night_raw_rate, night_ema_rate, day_veh_rate, night_veh_rate]
    cols = ["#60a5fa", "#1d4ed8", "#fdba74", "#c2410c", "#34d399", "#059669"]
    bars = axes[1, 1].bar(cats, vals, color=cols)
    axes[1, 1].set_ylim(0, 112)
    axes[1, 1].set_ylabel("Detection Rate (%)")
    axes[1, 1].set_title("Day vs. Night Robustness Benchmark")
    axes[1, 1].tick_params(axis="x", labelsize=8, rotation=16)
    for b, v in zip(bars, vals):
        axes[1, 1].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")

    fig.suptitle("Ring-Road Lane & Vehicle-Edge Detector — Day/Night Robustness", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== RING-ROAD LANE & VEHICLE-EDGE METRICS ===")
    print(f"Daytime Lane Detection   -> Raw Hough: {day_raw_rate:.1f}% | Temporal EMA: {day_ema_rate:.1f}% | Offset MAE: {day_mae:.3f} m")
    print(f"Nighttime Lane Detection -> Raw Hough: {night_raw_rate:.1f}% | Temporal EMA: {night_ema_rate:.1f}% | Offset MAE: {night_mae:.3f} m")
    print(f"Leading Vehicle Recall   -> Day: {day_veh_rate:.1f}% | Night: {night_veh_rate:.1f}%")


if __name__ == "__main__":
    main()
