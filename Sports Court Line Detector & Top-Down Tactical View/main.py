"""Entry point for Sports Court Line Detector & Top-Down Tactical View (CSE381 Tier 1 Project #6)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import detect_court_and_project_tactical
from src.utils import generate_broadcast_court_frames, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    print("[1/3] Generating 3 broadcast-angle futsal court tactical plays...")
    plays = generate_broadcast_court_frames(SAMPLE_DIR)

    print("[2/3] Detecting court lines via HSV+Hough, solving Homography & projecting 2D tactical diagrams...")
    results = [detect_court_and_project_tactical(p) for p in plays]

    mean_corner_px = float(np.mean([r.corner_reproj_err_px for r in results]))
    mean_loc_cm = float(np.mean([r.mean_player_error_cm for r in results]))

    print("[3/3] Exporting animated broadcast-to-tactical demo.gif & result_summary.png...")
    gif_frames = []
    for p, r in zip(plays, results):
        b_vis = cv2.resize(r.line_detection_vis, (420, 260), interpolation=cv2.INTER_AREA)
        w_vis = cv2.resize(r.warped_topdown_bgr, (420, 260), interpolation=cv2.INTER_AREA)
        t_vis = cv2.resize(r.tactical_board_bgr, (840, 250), interpolation=cv2.INTER_AREA)
        composite = np.vstack([np.hstack([b_vis, w_vis]), t_vis])
        gif_frames.append(composite)
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=950)

    r0 = results[0]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=140)
    axes[0, 0].imshow(cv2.cvtColor(plays[0].broadcast_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Broadcast Camera Input (play_01_build_up)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(r0.line_detection_vis, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"Detected Hough Lines & Perimeter Corners (Err: {r0.corner_reproj_err_px:.2f} px)")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(cv2.cvtColor(r0.warped_topdown_bgr, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title("Inverse-Homography Warped Top-Down View")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(cv2.cvtColor(r0.tactical_board_bgr, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f"2D Tactical Board + Voronoi Control (Loc Err: {r0.mean_player_error_cm:.1f} cm)")
    axes[1, 1].axis("off")

    fig.suptitle("Sports Court Line Detector & Top-Down Tactical View", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== SPORTS COURT TOP-DOWN TACTICAL METRICS ===")
    for p, r in zip(plays, results):
        print(f"  - {p.name:<24} | Corner Err: {r.corner_reproj_err_px:.2f} px | Ground Loc Err: {r.mean_player_error_cm:.1f} cm")
    print(f"Mean Court Corner Error       : {mean_corner_px:.2f} px")
    print(f"Mean Tactical Ground Error    : {mean_loc_cm:.1f} cm (across 40m x 20m futsal court)")


if __name__ == "__main__":
    main()
