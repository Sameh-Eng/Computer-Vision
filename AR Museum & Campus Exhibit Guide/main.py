"""Entry point for AR Museum & Campus Exhibit Guide (CSE381 Tier 2 Project #12)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import ARMuseumGuide
from src.utils import generate_ar_gallery_tour, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    print("[1/3] Synthesizing 18-frame moving-camera 3-marker ArUco museum gallery tour...")
    tour = generate_ar_gallery_tour(SAMPLE_DIR, n_frames=18)
    guide = ARMuseumGuide()

    print("[2/3] Running multi-marker ArUcoDetector + solvePnP 6-DoF pose & 3D/2D AR rendering...")
    t0 = time.perf_counter()
    results = [guide.process_frame(f) for f in tour]
    elapsed = time.perf_counter() - t0

    tot_det = sum(r.detected_count for r in results)
    tot_exp = sum(r.expected_count for r in results)
    recall_pct = 100.0 * tot_det / max(1, tot_exp)
    all_errs = [e for r in results for e in r.reproj_errors_px]
    mean_reproj = float(np.mean(all_errs))
    fps = len(tour) / max(elapsed, 1e-4)

    print("[3/3] Exporting animated AR gallery walkthrough demo.gif & result_summary.png...")
    save_animated_gif([r.annotated_bgr for r in results], ASSETS_DIR / "demo.gif", duration_ms=165)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=140)
    axes[0, 0].imshow(cv2.cvtColor(tour[3].frame_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Raw Moving-Camera Gallery Frame (3 Planar ArUco Markers)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(results[3].annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("Simultaneous 3-Marker 6-DoF AR Overlays (Frame 03)")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(cv2.cvtColor(results[12].annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title("Opposite Camera Pan Angle Pose Lock (Frame 12)")
    axes[1, 0].axis("off")

    frame_ids = np.arange(len(results))
    frame_errs = [float(np.mean(r.reproj_errors_px)) for r in results]
    axes[1, 1].plot(frame_ids, frame_errs, "o-", color="#2563eb", lw=1.8, label="Mean 4-Corner solvePnP Reproj Err (px)")
    axes[1, 1].axhline(mean_reproj, color="#16a34a", ls="--", lw=1.4, label=f"Tour Mean: {mean_reproj:.3f} px")
    axes[1, 1].set_xlabel("Video Tour Frame")
    axes[1, 1].set_ylabel("Reprojection Error (px)")
    axes[1, 1].set_title(f"6-DoF Pose Stability (Recall: {recall_pct:.1f}%, Speed: {fps:.0f} FPS)")
    axes[1, 1].legend(fontsize=8.5)
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle("AR Museum & Campus Exhibit Guide — Multi-Marker ArUco + solvePnP", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== AR MUSEUM & CAMPUS EXHIBIT GUIDE METRICS ===")
    print(f"Multi-Marker Detection Recall : {recall_pct:.1f}% ({tot_det}/{tot_exp} marker instances across {len(tour)} frames)")
    print(f"Mean solvePnP Reproj Error    : {mean_reproj:.4f} px")
    print(f"AR Pipeline Throughput        : {fps:.1f} FPS")


if __name__ == "__main__":
    main()
