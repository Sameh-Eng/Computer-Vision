"""Core algorithms for Camera & Image Pipeline Suite: Panorama Stitcher, Camera Calibration, and RAW Mini-ISP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class StitchResult:
    panorama_bgr: np.ndarray
    match_vis_bgr: np.ndarray
    tentative_matches: int
    ransac_inliers: int
    inlier_ratio_pct: float


def stitch_panorama(left_bgr: np.ndarray, right_bgr: np.ndarray, ratio_thresh: float = 0.72) -> StitchResult:
    """SIFT detection + Lowe ratio test + RANSAC homography + inverse-warped feather blending."""
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY), None)

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(des2, des1, k=2)  # map right -> left coordinate frame
    good = [m for m, n in knn if m.distance < ratio_thresh * n.distance]

    pts_right = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_left = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts_right, pts_left, cv2.RANSAC, 4.0)
    inlier_mask = mask.ravel().tolist()
    inliers = int(sum(inlier_mask))

    match_vis = cv2.drawMatches(
        right_bgr, kp2, left_bgr, kp1, good[:65], None,
        matchColor=(70, 230, 95),
        matchesMask=inlier_mask[:65],
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    h1, w1 = left_bgr.shape[:2]
    h2, w2 = right_bgr.shape[:2]
    corners_r = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners_r, H)
    all_pts = np.vstack((warped_corners, np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)))

    xmin, ymin = np.int32(np.floor(all_pts.min(axis=0).ravel()))
    xmax, ymax = np.int32(np.ceil(all_pts.max(axis=0).ravel()))
    T = np.array([[1.0, 0.0, -xmin], [0.0, 1.0, -ymin], [0.0, 0.0, 1.0]], dtype=np.float64)

    out_w, out_h = int(xmax - xmin), int(ymax - ymin)
    warped_right = cv2.warpPerspective(right_bgr, T @ H, (out_w, out_h))
    mask_right = cv2.warpPerspective(np.full((h2, w2), 255, dtype=np.uint8), T @ H, (out_w, out_h))

    canvas_left = np.zeros_like(warped_right)
    mask_left = np.zeros((out_h, out_w), dtype=np.uint8)
    ox, oy = int(-xmin), int(-ymin)
    canvas_left[oy : oy + h1, ox : ox + w1] = left_bgr
    mask_left[oy : oy + h1, ox : ox + w1] = 255

    # Distance-transform feather weights across overlap zone
    w_l = cv2.distanceTransform((mask_left > 0).astype(np.uint8), cv2.DIST_L2, 5)
    w_r = cv2.distanceTransform((mask_right > 0).astype(np.uint8), cv2.DIST_L2, 5)
    denom = np.maximum(w_l + w_r, 1e-5)
    alpha_l = (w_l / denom)[:, :, None]
    alpha_r = (w_r / denom)[:, :, None]

    blended = np.clip(canvas_left.astype(np.float32) * alpha_l + warped_right.astype(np.float32) * alpha_r, 0, 255).astype(np.uint8)
    return StitchResult(
        panorama_bgr=blended,
        match_vis_bgr=match_vis,
        tentative_matches=len(good),
        ransac_inliers=inliers,
        inlier_ratio_pct=100.0 * inliers / max(1, len(good)),
    )


@dataclass
class CalibrationResult:
    rms_error_px: float
    K_est: np.ndarray
    dist_est: np.ndarray
    focal_error_pct: float
    undistorted_sample: np.ndarray
    detected_vis: np.ndarray


def calibrate_camera_from_views(
    views: List[np.ndarray],
    K_gt: np.ndarray,
    pattern_size: Tuple[int, int] = (8, 6),
    square_size_mm: float = 26.0,
) -> CalibrationResult:
    """Detect inner chessboard corners with sub-pixel refinement and run Zhang planar calibration."""
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_mm

    obj_points: List[np.ndarray] = []
    img_points: List[np.ndarray] = []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    detected_vis = views[0].copy()

    for idx, img in enumerate(views):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray, pattern_size, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if found:
            refined = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(refined)
            if idx == 0:
                cv2.drawChessboardCorners(detected_vis, pattern_size, refined, True)

    h, w = views[0].shape[:2]
    rms, K_est, dist_est, _, _ = cv2.calibrateCamera(obj_points, img_points, (w, h), None, None)
    undist = cv2.undistort(views[0], K_est, dist_est)

    fx_err = abs(float(K_est[0, 0]) - float(K_gt[0, 0])) / float(K_gt[0, 0]) * 100.0
    return CalibrationResult(
        rms_error_px=float(rms),
        K_est=K_est,
        dist_est=dist_est,
        focal_error_pct=fx_err,
        undistorted_sample=undist,
        detected_vis=detected_vis,
    )


@dataclass
class ISPResult:
    stages_bgr: Dict[str, np.ndarray]
    psnr_db: float
    wb_gains: Tuple[float, float, float]


def run_mini_isp(
    raw_u16: np.ndarray,
    gt_srgb_bgr: np.ndarray,
    black_level: float = 256.0,
    white_level: float = 4095.0,
) -> ISPResult:
    """Execute 4-stage RAW RGGB ISP: Black-Level -> Bilinear Demosaic -> Gray-World WB -> sRGB Gamma."""
    H, W = raw_u16.shape
    raw_vis = np.clip((raw_u16.astype(np.float32) / white_level) * 255.0, 0, 255).astype(np.uint8)
    raw_mosaic_bgr = cv2.cvtColor(raw_vis, cv2.COLOR_GRAY2BGR)

    # Stage 1: Black-level subtraction & [0..1] linear normalization
    lin_mosaic = np.clip((raw_u16.astype(np.float32) - black_level) / (white_level - black_level), 0.0, 1.0)

    # Stage 2: Bilinear RGGB Demosaicing via separable kernel interpolation
    mask_r = np.zeros((H, W), dtype=np.float32); mask_r[0::2, 0::2] = 1.0
    mask_g = np.zeros((H, W), dtype=np.float32); mask_g[0::2, 1::2] = 1.0; mask_g[1::2, 0::2] = 1.0
    mask_b = np.zeros((H, W), dtype=np.float32); mask_b[1::2, 1::2] = 1.0

    k_rb = np.array([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]], dtype=np.float32)
    k_g = np.array([[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)

    R = cv2.filter2D(lin_mosaic * mask_r, -1, k_rb, borderType=cv2.BORDER_REFLECT)
    G = cv2.filter2D(lin_mosaic * mask_g, -1, k_g, borderType=cv2.BORDER_REFLECT)
    B = cv2.filter2D(lin_mosaic * mask_b, -1, k_rb, borderType=cv2.BORDER_REFLECT)
    demosaic_rgb = np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)

    # Stage 3: Gray-World White Balance (align channel means to Green reference & normalize exposure)
    means = demosaic_rgb.mean(axis=(0, 1)) + 1e-6
    g_gain = 1.0
    r_gain = float(means[1] / means[0])
    b_gain = float(means[1] / means[2])
    wb_rgb = demosaic_rgb * np.array([r_gain, g_gain, b_gain], dtype=np.float32)[None, None, :]
    wb_rgb = np.clip(wb_rgb / np.percentile(wb_rgb, 99.6), 0.0, 1.0)

    # Stage 4: Gamma 2.2 encoding to displayable 8-bit sRGB
    gamma_rgb = np.power(np.clip(wb_rgb, 0.0, 1.0), 1.0 / 2.2)
    final_bgr = np.clip(np.round(gamma_rgb[:, :, ::-1] * 255.0), 0, 255).astype(np.uint8)

    demosaic_vis = np.clip(np.round(demosaic_rgb[:, :, ::-1] * 255.0), 0, 255).astype(np.uint8)
    wb_lin_vis = np.clip(np.round(wb_rgb[:, :, ::-1] * 255.0), 0, 255).astype(np.uint8)

    mse = float(np.mean((final_bgr.astype(np.float32) - gt_srgb_bgr.astype(np.float32)) ** 2))
    psnr = 10.0 * np.log10((255.0 ** 2) / max(mse, 1e-6))

    return ISPResult(
        stages_bgr={
            "1_raw_bayer": raw_mosaic_bgr,
            "2_demosaiced_linear": demosaic_vis,
            "3_white_balanced_linear": wb_lin_vis,
            "4_final_srgb_gamma": final_bgr,
        },
        psnr_db=float(psnr),
        wb_gains=(r_gain, g_gain, b_gain),
    )
