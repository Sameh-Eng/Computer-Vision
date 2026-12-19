"""Entry point for Smart Parking Occupancy Counter (CSE381 Tier 2 Project #7)."""

from __future__ import annotations

import json
from pathlib import Path

from src.pipeline import SmartParkingPipeline, save_result_summary
from src.utils import generate_parking_sequence, save_animated_gif, simulate_full_day_occupancy


BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    assets_dir = BASE_DIR / "assets"
    sample_dir = assets_dir / "sample_input"
    gif_path = assets_dir / "demo.gif"
    summary_path = assets_dir / "result_summary.png"

    print("[1/4] Generating 30-frame angled 12-bay campus parking sequence with moving shadows...")
    dataset = generate_parking_sequence(sample_dir=sample_dir, seed=38107)

    print("[2/4] Calibrating perspective bay ROIs & running hybrid MOG2 + Canny/Sobel + HSV detector...")
    pipeline = SmartParkingPipeline(
        calibration=dataset["calibration"],
        empty_reference_bgr=dataset["empty_reference"],
    )
    results = pipeline.run_sequence(frames=dataset["frames"], gt=dataset["ground_truth"])

    print("[3/4] Simulating full-day campus telemetry & rendering result_summary.png + demo.gif...")
    day_sim = simulate_full_day_occupancy(seed=38177)
    bay_ids = [b["id"] for b in dataset["calibration"]["bays"]]
    day_metrics = save_result_summary(
        results=results,
        day_sim=day_sim,
        gt=dataset["ground_truth"],
        bay_ids=bay_ids,
        out_path=summary_path,
    )
    save_animated_gif(results["annotated_frames"], out_path=gif_path, duration_ms=175)

    metrics = {**results["metrics"], **day_metrics}
    (assets_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("[4/4] Verification summary:")
    print(f"  - MOG2-Only Baseline Accuracy : {metrics['mog2_only_accuracy_pct']:.2f}%")
    print(f"  - Raw Hybrid Single-Frame Acc : {metrics['raw_hybrid_accuracy_pct']:.2f}% (false flickers: {metrics['raw_false_flickers']})")
    print(f"  - Smoothed Hybrid Bay Accuracy: {metrics['smoothed_accuracy_pct']:.2f}% (false flickers: {metrics['smoothed_false_flickers']})")
    print(f"  - False-Flicker Reduction     : {metrics['flicker_reduction_pct']:.1f}%")
    print(f"  - Peak Daily Occupancy Rate   : {metrics['daily_peak_occupancy_pct']:.1f}% at {metrics['daily_peak_time']} (daily mean: {metrics['daily_mean_occupancy_pct']:.1f}%)")
    print(f"  - Saved GIF                   : {gif_path}")
    print(f"  - Saved Summary Chart         : {summary_path}")


if __name__ == "__main__":
    main()
