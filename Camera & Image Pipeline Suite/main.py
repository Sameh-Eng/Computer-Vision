"""Entry point for Camera & Image Pipeline Suite (CSE381 Milestone 2: Labs 5-9)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import calibrate_camera_from_views, run_mini_isp, stitch_panorama
from src.utils import (
    generate_chessboard_views,
    generate_color_reference_and_raw,
    generate_panorama_pair,
    save_animated_gif,
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def _make_banner_card(img_bgr: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    canvas = np.full((420, 720, 3), (24, 28, 35), dtype=np.uint8)
    h, w = img_bgr.shape[:2]
    scale = min(690.0 / w, 335.0 / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (720 - nw) // 2
    y0 = 62 + (345 - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    cv2.putText(canvas, title, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 245, 250), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (130, 215, 250), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Running Module A: SIFT + RANSAC Homography Panorama Stitcher...")
    left_img, right_img = generate_panorama_pair(SAMPLE_DIR)
    stitch_res = stitch_panorama(left_img, right_img)

    print("[2/3] Running Module B: Zhang Planar Camera Calibration across 8 chessboard views...")
    calib_views, K_gt, dist_gt = generate_chessboard_views(SAMPLE_DIR, n_views=8)
    calib_res = calibrate_camera_from_views(calib_views, K_gt)

    print("[3/3] Running Module C: 12-bit RGGB Bayer RAW Mini-ISP...")
    gt_srgb, raw_u16 = generate_color_reference_and_raw(SAMPLE_DIR)
    isp_res = run_mini_isp(raw_u16, gt_srgb)

    ph, pw = stitch_res.panorama_bgr.shape[:2]
    gif_frames = [
        _make_banner_card(
            stitch_res.match_vis_bgr,
            "Module 1A: SIFT Feature Matching & RANSAC Inliers",
            f"Inliers: {stitch_res.ransac_inliers}/{stitch_res.tentative_matches} ({stitch_res.inlier_ratio_pct:.1f}%)",
        ),
        _make_banner_card(
            stitch_res.panorama_bgr,
            "Module 1B: Feather-Blended Inverse-Warped Panorama",
            f"Output Canvas: {pw}x{ph} px seamless mosaic",
        ),
        _make_banner_card(
            np.hstack([calib_res.detected_vis, calib_res.undistorted_sample]),
            "Module 2: Planar Camera Calibration & Radial Undistortion",
            f"RMS Reprojection Error: {calib_res.rms_error_px:.3f} px | Focal Error: {calib_res.focal_error_pct:.2f}%",
        ),
        _make_banner_card(
            np.hstack([isp_res.stages_bgr["1_raw_bayer"], isp_res.stages_bgr["2_demosaiced_linear"]]),
            "Module 3A: 12-Bit RGGB Mosaic -> Bilinear Demosaicing",
            "Green-dominant native linear sensor response before white balance",
        ),
        _make_banner_card(
            np.hstack([isp_res.stages_bgr["3_white_balanced_linear"], isp_res.stages_bgr["4_final_srgb_gamma"]]),
            "Module 3B: Gray-World White Balance -> sRGB Gamma 2.2",
            f"Recovered Color Target PSNR: {isp_res.psnr_db:.2f} dB",
        ),
    ]
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=850)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=140)
    axes[0, 0].imshow(cv2.cvtColor(stitch_res.match_vis_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"SIFT + RANSAC ({stitch_res.ransac_inliers}/{stitch_res.tentative_matches} inliers)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(stitch_res.panorama_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"Blended Panorama ({pw}x{ph} px)")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(cv2.cvtColor(np.hstack([calib_res.detected_vis, calib_res.undistorted_sample]), cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title(f"Calibration Undistortion (RMS: {calib_res.rms_error_px:.3f} px)")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(cv2.cvtColor(isp_res.stages_bgr["1_raw_bayer"], cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title("12-Bit RGGB Bayer Sensor Mosaic")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(cv2.cvtColor(isp_res.stages_bgr["2_demosaiced_linear"], cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title("Linear Demosaiced (Unbalanced)")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(cv2.cvtColor(isp_res.stages_bgr["4_final_srgb_gamma"], cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title(f"Final Mini-ISP sRGB (PSNR: {isp_res.psnr_db:.2f} dB)")
    axes[1, 2].axis("off")

    fig.suptitle("Camera & Image Pipeline Suite — Geometry, Calibration & Radiometric ISP", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== CAMERA & IMAGE PIPELINE SUITE METRICS ===")
    print(f"Panorama RANSAC Inliers : {stitch_res.ransac_inliers}/{stitch_res.tentative_matches} ({stitch_res.inlier_ratio_pct:.1f}%) | Canvas: {pw}x{ph} px")
    print(f"Camera Calibration RMS  : {calib_res.rms_error_px:.3f} px | Estimated fx={calib_res.K_est[0,0]:.1f} vs GT={K_gt[0,0]:.1f} ({calib_res.focal_error_pct:.2f}% err)")
    print(f"Mini-ISP Recovery PSNR  : {isp_res.psnr_db:.2f} dB | Gray-World Gains (R,G,B)=({isp_res.wb_gains[0]:.2f}, {isp_res.wb_gains[1]:.2f}, {isp_res.wb_gains[2]:.2f})")


if __name__ == "__main__":
    main()
