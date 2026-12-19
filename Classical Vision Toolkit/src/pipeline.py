"""Core classical computer vision pipelines: Lane Detection, From-Scratch Harris, SIFT + RANSAC."""

import cv2
import numpy as np
from scipy.ndimage import convolve, gaussian_filter, maximum_filter


def run_lane_detection(highway_bgr: np.ndarray) -> dict:
    """Canny + Trapezoidal ROI + HoughLinesP lane boundary & corridor detector."""
    h, w = highway_bgr.shape[:2]
    gray = cv2.cvtColor(highway_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges_full = cv2.Canny(blurred, 55, 145)

    roi_poly = np.array([[68, h - 1], [272, 192], [368, 192], [572, h - 1]], dtype=np.int32)
    roi_mask = np.zeros_like(edges_full)
    cv2.fillPoly(roi_mask, [roi_poly], 255)
    edges_roi = cv2.bitwise_and(edges_full, roi_mask)

    raw_edge_px = int(np.count_nonzero(edges_full))
    roi_edge_px = int(np.count_nonzero(edges_roi))
    rejected_pct = 100.0 * (1.0 - roi_edge_px / max(raw_edge_px, 1))

    lines = cv2.HoughLinesP(
        edges_roi, rho=1.0, theta=np.pi / 180.0, threshold=22, minLineLength=18, maxLineGap=28
    )

    left_pts_y, left_pts_x = [], []
    right_pts_y, right_pts_x = [], []
    center_segments = []
    total_segments = 0 if lines is None else len(lines)
    accepted_segments = 0

    if lines is not None:
        for seg in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = map(int, seg)
            dx, dy = x2 - x1, y2 - y1
            length = float(np.hypot(dx, dy))
            if abs(dx) < 8 and abs(dy) > 10 and 295 <= 0.5 * (x1 + x2) <= 345:
                center_segments.append((x1, y1, x2, y2))
                accepted_segments += 1
                continue
            if dx == 0:
                continue
            slope = dy / dx
            if -2.2 < slope < -0.55 and max(x1, x2) < w * 0.52:
                w_rep = max(1, int(length // 6))
                left_pts_x.extend([x1, x2] * w_rep)
                left_pts_y.extend([y1, y2] * w_rep)
                accepted_segments += 1
            elif 0.55 < slope < 2.2 and min(x1, x2) > w * 0.48:
                w_rep = max(1, int(length // 6))
                right_pts_x.extend([x1, x2] * w_rep)
                right_pts_y.extend([y1, y2] * w_rep)
                accepted_segments += 1

    # Fit x = m*y + b for left and right boundaries
    y_bottom, y_top = h - 1, 198
    left_fit = np.polyfit(left_pts_y, left_pts_x, 1)
    right_fit = np.polyfit(right_pts_y, right_pts_x, 1)

    lx_bot, lx_top = int(np.polyval(left_fit, y_bottom)), int(np.polyval(left_fit, y_top))
    rx_bot, rx_top = int(np.polyval(right_fit, y_bottom)), int(np.polyval(right_fit, y_top))

    # Vanishing point where m_l * y + b_l = m_r * y + b_r
    vy = float((right_fit[1] - left_fit[1]) / (left_fit[0] - right_fit[0]))
    vx = float(np.polyval(left_fit, vy))

    overlay = highway_bgr.copy()
    corridor = np.zeros_like(highway_bgr)
    lane_poly = np.array([[lx_bot, y_bottom], [lx_top, y_top], [rx_top, y_top], [rx_bot, y_bottom]], dtype=np.int32)
    cv2.fillPoly(corridor, [lane_poly], (70, 195, 95))
    overlay = cv2.addWeighted(overlay, 1.0, corridor, 0.30, 0)

    cv2.polylines(overlay, [roi_poly], True, (235, 190, 65), 1, cv2.LINE_AA)
    cv2.line(overlay, (lx_bot, y_bottom), (lx_top, y_top), (50, 235, 105), 5, cv2.LINE_AA)
    cv2.line(overlay, (rx_bot, y_bottom), (rx_top, y_top), (45, 175, 255), 5, cv2.LINE_AA)
    for x1, y1, x2, y2 in center_segments:
        cv2.line(overlay, (x1, y1), (x2, y2), (255, 110, 220), 3, cv2.LINE_AA)
    cv2.circle(overlay, (int(round(vx)), int(round(vy))), 6, (40, 40, 250), -1, cv2.LINE_AA)

    edges_vis = cv2.cvtColor(edges_full, cv2.COLOR_GRAY2BGR)
    edges_vis[edges_roi > 0] = (90, 240, 130)
    cv2.polylines(edges_vis, [roi_poly], True, (50, 200, 255), 2, cv2.LINE_AA)

    return {
        "edges_vis": edges_vis,
        "overlay": overlay,
        "total_segments": total_segments,
        "accepted_segments": accepted_segments,
        "rejected_edge_pct": rejected_pct,
        "vanishing_point": (vx, vy),
        "left_slope_dx_dy": float(left_fit[0]),
        "right_slope_dx_dy": float(right_fit[0]),
    }


def harris_corners_from_scratch(
    gray_u8: np.ndarray,
    k: float = 0.04,
    sigma: float = 1.4,
    thresh_ratio: float = 0.015,
    nms_size: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Harris corner response R = det(M) - k*trace(M)^2 + 2D NMS strictly from scratch."""
    img = gray_u8.astype(np.float32) / 255.0
    kx = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float32)
    ky = kx.T

    ix = convolve(img, kx, mode="reflect")
    iy = convolve(img, ky, mode="reflect")

    sxx = gaussian_filter(ix * ix, sigma=sigma)
    syy = gaussian_filter(iy * iy, sigma=sigma)
    sxy = gaussian_filter(ix * iy, sigma=sigma)

    det_m = sxx * syy - sxy * sxy
    trace_m = sxx + syy
    response = det_m - k * (trace_m * trace_m)

    r_max = float(response.max())
    if r_max <= 0:
        return np.zeros((0, 2), dtype=np.float32), response

    local_max = (maximum_filter(response, size=nms_size) == response) & (response > thresh_ratio * r_max)
    border = 10
    local_max[:border, :] = False
    local_max[-border:, :] = False
    local_max[:, :border] = False
    local_max[:, -border:] = False

    ys, xs = np.nonzero(local_max)
    scores = response[ys, xs]
    order = np.argsort(-scores)
    coords_xy = np.stack([xs[order], ys[order]], axis=1).astype(np.float32)
    return coords_xy, response


def opencv_harris_nms(
    gray_u8: np.ndarray,
    k: float = 0.04,
    thresh_ratio: float = 0.015,
    nms_size: int = 11,
) -> np.ndarray:
    """Reference OpenCV cv2.cornerHarris with matching local non-maximum suppression."""
    resp = cv2.cornerHarris(gray_u8.astype(np.float32) / 255.0, blockSize=5, ksize=3, k=k)
    r_max = float(resp.max())
    local_max = (maximum_filter(resp, size=nms_size) == resp) & (resp > thresh_ratio * r_max)
    border = 10
    local_max[:border, :] = False
    local_max[-border:, :] = False
    local_max[:, :border] = False
    local_max[:, -border:] = False
    ys, xs = np.nonzero(local_max)
    order = np.argsort(-resp[ys, xs])
    return np.stack([xs[order], ys[order]], axis=1).astype(np.float32)


def _match_rate(pts_a: np.ndarray, pts_b: np.ndarray, tol_px: float = 3.5) -> float:
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0.0
    dists = np.linalg.norm(pts_a[:, None, :] - pts_b[None, :, :], axis=2)
    return 100.0 * float(np.mean(dists.min(axis=1) <= tol_px))


def evaluate_harris_detector(corners_bgr: np.ndarray, corners_rot_bgr: np.ndarray, rot_mat: np.ndarray) -> dict:
    """Compare from-scratch Harris against cv2.cornerHarris including 30-deg rotation repeatability."""
    gray = cv2.cvtColor(corners_bgr, cv2.COLOR_BGR2GRAY)
    gray_rot = cv2.cvtColor(corners_rot_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    scratch_pts, response = harris_corners_from_scratch(gray)
    scratch_rot_pts, _ = harris_corners_from_scratch(gray_rot)

    cv_pts = opencv_harris_nms(gray)
    cv_rot_pts = opencv_harris_nms(gray_rot)

    agreement_pct = _match_rate(scratch_pts, cv_pts, tol_px=3.5)

    def _repeatability(base_pts: np.ndarray, rot_pts: np.ndarray) -> float:
        homog = np.hstack([base_pts, np.ones((len(base_pts), 1), dtype=np.float32)])
        proj = (rot_mat @ homog.T).T
        inside = (
            (proj[:, 0] >= 12) & (proj[:, 0] < w - 12) &
            (proj[:, 1] >= 12) & (proj[:, 1] < h - 12)
        )
        valid_proj = proj[inside]
        return _match_rate(valid_proj, rot_pts, tol_px=3.5)

    scratch_rep = _repeatability(scratch_pts, scratch_rot_pts)
    opencv_rep = _repeatability(cv_pts, cv_rot_pts)

    # Visualizations: response heatmap + overlaid Scratch vs OpenCV corners
    pos_resp = np.clip(response, 0, None)
    norm_resp = np.power(pos_resp / max(float(pos_resp.max()), 1e-9), 0.35)
    heatmap_bgr = cv2.applyColorMap((norm_resp * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

    compare_bgr = corners_bgr.copy()
    for x, y in cv_pts:
        cv2.circle(compare_bgr, (int(round(x)), int(round(y))), 6, (235, 130, 35), 1, cv2.LINE_AA)
    for x, y in scratch_pts:
        cv2.drawMarker(
            compare_bgr, (int(round(x)), int(round(y))),
            (45, 215, 75), markerType=cv2.MARKER_CROSS, markerSize=9, thickness=2
        )

    rot_vis = corners_rot_bgr.copy()
    for x, y in scratch_rot_pts:
        cv2.circle(rot_vis, (int(round(x)), int(round(y))), 5, (45, 215, 75), 2, cv2.LINE_AA)

    return {
        "scratch_count": len(scratch_pts),
        "opencv_count": len(cv_pts),
        "agreement_pct": agreement_pct,
        "scratch_repeatability_pct": scratch_rep,
        "opencv_repeatability_pct": opencv_rep,
        "heatmap_bgr": heatmap_bgr,
        "compare_bgr": compare_bgr,
        "rot_vis_bgr": rot_vis,
    }


def run_sift_ratio_ablation(
    ref_bgr: np.ndarray,
    tgt_bgr: np.ndarray,
    h_gt: np.ndarray,
    ratios: tuple = (0.50, 0.65, 0.75, 0.90),
) -> dict:
    """Detect SIFT keypoints and run Lowe's ratio test + RANSAC homography ablation."""
    cv2.setRNGSeed(42)
    gray_ref = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    gray_tgt = cv2.cvtColor(tgt_bgr, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray_ref, None)
    kp2, des2 = sift.detectAndCompute(gray_tgt, None)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn_matches = bf.knnMatch(des1, des2, k=2)

    sh, sw = gray_ref.shape
    corners_ref = np.float32([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]]).reshape(-1, 1, 2)
    gt_proj = cv2.perspectiveTransform(corners_ref, h_gt)

    rows = []
    vis_match_bgr = None

    for ratio in ratios:
        cv2.setRNGSeed(42)
        good = [m for m, n in knn_matches if m.distance < ratio * n.distance]
        num_good = len(good)
        inliers = 0
        inlier_rate = 0.0
        reproj_err = float("nan")
        mask_arr = None
        h_est = None

        if num_good >= 4:
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            h_est, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
            if mask is not None and h_est is not None:
                mask_arr = mask.ravel().astype(bool)
                inliers = int(mask_arr.sum())
                inlier_rate = 100.0 * inliers / num_good
                est_proj = cv2.perspectiveTransform(corners_ref, h_est)
                reproj_err = float(np.mean(np.linalg.norm(est_proj.reshape(-1, 2) - gt_proj.reshape(-1, 2), axis=1)))

        rows.append(
            {
                "ratio": ratio,
                "tentative_matches": num_good,
                "ransac_inliers": inliers,
                "inlier_rate_pct": inlier_rate,
                "corner_error_px": reproj_err,
            }
        )

        if abs(ratio - 0.75) < 1e-6:
            tgt_box = tgt_bgr.copy()
            if h_est is not None:
                est_quad = np.int32(np.round(cv2.perspectiveTransform(corners_ref, h_est).reshape(-1, 1, 2)))
                cv2.polylines(tgt_box, [est_quad], True, (45, 235, 95), 3, cv2.LINE_AA)

            # Side-by-side match canvas showing RANSAC inliers (green) and outliers (red)
            canvas = np.hstack([ref_bgr, tgt_box])
            step = max(1, len(good) // 65)
            for idx in range(0, len(good), step):
                m = good[idx]
                p1 = tuple(int(round(v)) for v in kp1[m.queryIdx].pt)
                p2 = (int(round(kp2[m.trainIdx].pt[0])) + sw, int(round(kp2[m.trainIdx].pt[1])))
                is_in = bool(mask_arr[idx]) if mask_arr is not None else False
                color = (60, 230, 95) if is_in else (55, 65, 235)
                cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
                cv2.circle(canvas, p1, 3, color, -1, cv2.LINE_AA)
                cv2.circle(canvas, p2, 3, color, -1, cv2.LINE_AA)
            vis_match_bgr = canvas

    return {
        "kp_ref_count": len(kp1),
        "kp_tgt_count": len(kp2),
        "ablation_rows": rows,
        "match_vis_bgr": vis_match_bgr,
    }
