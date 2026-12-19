"""White court-line segmentation, structural Hough line intersection homography, and 2D tactical projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .utils import (
    COURT_LEN_M,
    COURT_WID_M,
    MARGIN_PX,
    SCALE_PX_PER_M,
    TOP_H,
    TOP_W,
    BroadcastFrameGT,
    render_canonical_court_template,
)


def _intersect_lines(l1: Tuple[float, float, float], l2: Tuple[float, float, float]) -> Tuple[float, float]:
    """Intersect two homogeneous lines a*x + b*y + c = 0."""
    p = np.cross(np.array(l1, dtype=np.float64), np.array(l2, dtype=np.float64))
    return float(p[0] / (p[2] + 1e-9)), float(p[1] / (p[2] + 1e-9))


def _fit_line_homogeneous(pts: np.ndarray) -> Tuple[float, float, float]:
    """Fit a*x + b*y + c = 0 via `cv2.fitLine` on (N, 2) segment endpoints."""
    vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    a = float(-vy)
    b = float(vx)
    c = float(vy * x0 - vx * y0)
    return (a, b, c)


@dataclass
class CourtWarpResult:
    line_detection_vis: np.ndarray
    warped_topdown_bgr: np.ndarray
    tactical_board_bgr: np.ndarray
    H_est: np.ndarray
    corner_reproj_err_px: float
    mean_player_error_cm: float


def detect_court_and_project_tactical(gt: BroadcastFrameGT) -> CourtWarpResult:
    """Detect outer court sidelines & goal lines via HSV+Hough, solve Homography, and project tactical board."""
    img = gt.broadcast_bgr
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Isolate green turf hull first so stadium stands clutter is excluded
    turf_mask = cv2.inRange(hsv, (35, 35, 45), (88, 255, 220))
    turf_mask = cv2.morphologyEx(turf_mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    cnts, _ = cv2.findContours(turf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_mask = np.zeros_like(turf_mask)
    if cnts:
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        cv2.drawContours(hull_mask, [hull], -1, 255, -1)
        hull_mask = cv2.dilate(hull_mask, np.ones((7, 7), np.uint8))

    # White court-line mask inside turf hull (high value, low saturation)
    white_mask = cv2.inRange(hsv, (0, 0, 185), (180, 58, 255))
    white_mask = cv2.bitwise_and(white_mask, hull_mask)
    edges = cv2.Canny(white_mask, 50, 150)

    segs = cv2.HoughLinesP(edges, 1.0, np.pi / 180.0, threshold=32, minLineLength=40, maxLineGap=25)
    vis = img.copy()

    top_pts, bot_pts, left_pts, right_pts = [], [], [], []
    H_img, W_img = img.shape[:2]

    if segs is not None:
        for x1, y1, x2, y2 in segs.reshape(-1, 4):
            dx, dy = float(x2 - x1), float(y2 - y1)
            ang = abs(np.degrees(np.arctan2(dy, dx)))
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            cv2.line(vis, (int(x1), int(y1)), (int(x2), int(y2)), (255, 190, 40), 1, cv2.LINE_AA)

            # Classify outer horizontal touchlines (far top vs near bottom) and angled goal lines (left vs right)
            if ang < 14.0 or ang > 166.0:
                if my < 165:
                    top_pts.extend([[x1, y1], [x2, y2]])
                elif my > 365:
                    bot_pts.extend([[x1, y1], [x2, y2]])
            elif 22.0 <= ang <= 78.0 or 102.0 <= ang <= 158.0:
                slope = dy / (dx + 1e-6)
                if slope < -0.35 and mx < 260:
                    left_pts.extend([[x1, y1], [x2, y2]])
                elif slope > 0.35 and mx > W_img - 260:
                    right_pts.extend([[x1, y1], [x2, y2]])

    l_top = _fit_line_homogeneous(np.array(top_pts))
    l_bot = _fit_line_homogeneous(np.array(bot_pts))
    l_left = _fit_line_homogeneous(np.array(left_pts))
    l_right = _fit_line_homogeneous(np.array(right_pts))

    # Intersect structural perimeter lines -> detected TL, TR, BR, BL corners in broadcast image
    det_corners = np.float32(
        [
            _intersect_lines(l_top, l_left),
            _intersect_lines(l_top, l_right),
            _intersect_lines(l_bot, l_right),
            _intersect_lines(l_bot, l_left),
        ]
    )

    for i in range(4):
        p1 = tuple(np.round(det_corners[i]).astype(int))
        p2 = tuple(np.round(det_corners[(i + 1) % 4]).astype(int))
        cv2.line(vis, p1, p2, (50, 245, 95), 3, cv2.LINE_AA)
        cv2.circle(vis, p1, 6, (40, 60, 250), -1, cv2.LINE_AA)

    dst_template = np.float32(
        [
            [MARGIN_PX, MARGIN_PX],
            [TOP_W - MARGIN_PX, MARGIN_PX],
            [TOP_W - MARGIN_PX, TOP_H - MARGIN_PX],
            [MARGIN_PX, TOP_H - MARGIN_PX],
        ]
    )
    H_est, _ = cv2.findHomography(det_corners, dst_template)
    warped_top = cv2.warpPerspective(img, H_est, (TOP_W, TOP_H))

    # Corner accuracy vs exact ground-truth inverse corners
    gt_corners = cv2.perspectiveTransform(dst_template.reshape(-1, 1, 2), gt.H_top_to_broad).reshape(4, 2)
    corner_err = float(np.mean(np.linalg.norm(det_corners - gt_corners, axis=1)))

    # Stretch Goal: Project player foot points & ball onto clean 2D tactical coaching board + Voronoi control tint
    board = render_canonical_court_template(draw_grid=False)
    proj_a_px, proj_b_px = [], []
    ball_px = (TOP_W // 2, TOP_H // 2)
    err_cm_list = []

    gt_all_m = (
        [(x, y, 0) for x, y in gt.players_team_a_m]
        + [(x, y, 1) for x, y in gt.players_team_b_m]
        + [(gt.ball_m[0], gt.ball_m[1], 2)]
    )

    for (u, v, tid), (gx_m, gy_m, _) in zip(gt.players_img_px, gt_all_m):
        pt_top = cv2.perspectiveTransform(np.float32([[[u, v]]]), H_est).ravel()
        px, py = float(pt_top[0]), float(pt_top[1])
        est_xm = (px - MARGIN_PX) / SCALE_PX_PER_M
        est_ym = (py - MARGIN_PX) / SCALE_PX_PER_M
        err_cm_list.append(float(np.hypot(est_xm - gx_m, est_ym - gy_m) * 100.0))

        if tid == 0:
            proj_a_px.append((px, py))
        elif tid == 1:
            proj_b_px.append((px, py))
        else:
            ball_px = (int(round(px)), int(round(py)))

    # Spatial Voronoi pitch-control overlay on tactical board
    yy, xx = np.mgrid[MARGIN_PX : TOP_H - MARGIN_PX : 4, MARGIN_PX : TOP_W - MARGIN_PX : 4]
    grid_pts = np.stack([xx, yy], axis=-1).astype(np.float32)  # (gh, gw, 2)
    pa = np.array(proj_a_px, dtype=np.float32)
    pb = np.array(proj_b_px, dtype=np.float32)
    da = np.linalg.norm(grid_pts[:, :, None, :] - pa[None, None, :, :], axis=-1).min(axis=-1)
    db = np.linalg.norm(grid_pts[:, :, None, :] - pb[None, None, :, :], axis=-1).min(axis=-1)

    vor_small = np.zeros((da.shape[0], da.shape[1], 3), dtype=np.uint8)
    vor_small[da < db] = (70, 85, 220)   # Team A Red control zone
    vor_small[da >= db] = (230, 185, 55) # Team B Gold/Cyan control zone
    vor_up = cv2.resize(vor_small, (TOP_W - 2 * MARGIN_PX, TOP_H - 2 * MARGIN_PX), interpolation=cv2.INTER_NEAREST)
    roi_b = board[MARGIN_PX : TOP_H - MARGIN_PX, MARGIN_PX : TOP_W - MARGIN_PX]
    board[MARGIN_PX : TOP_H - MARGIN_PX, MARGIN_PX : TOP_W - MARGIN_PX] = cv2.addWeighted(roi_b, 0.78, vor_up, 0.22, 0)

    # Draw formation links, players, and ball
    for idx, (px, py) in enumerate(proj_a_px, 1):
        ip = (int(round(px)), int(round(py)))
        cv2.circle(board, ip, 11, (40, 55, 230), -1, cv2.LINE_AA)
        cv2.circle(board, ip, 11, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(board, f"A{idx}", (ip[0] - 8, ip[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    for idx, (px, py) in enumerate(proj_b_px, 1):
        ip = (int(round(px)), int(round(py)))
        cv2.circle(board, ip, 11, (240, 185, 35), -1, cv2.LINE_AA)
        cv2.circle(board, ip, 11, (25, 30, 35), 2, cv2.LINE_AA)
        cv2.putText(board, f"B{idx}", (ip[0] - 8, ip[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1)

    cv2.circle(board, ball_px, 7, (25, 240, 255), -1, cv2.LINE_AA)
    cv2.circle(board, ball_px, 9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        board,
        f"{gt.name} | Top-Down Tactical Projection (Mean Loc Err: {np.mean(err_cm_list):.1f} cm)",
        (MARGIN_PX, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (245, 248, 250),
        1,
        cv2.LINE_AA,
    )

    return CourtWarpResult(
        line_detection_vis=vis,
        warped_topdown_bgr=warped_top,
        tactical_board_bgr=board,
        H_est=H_est,
        corner_reproj_err_px=corner_err,
        mean_player_error_cm=float(np.mean(err_cm_list)),
    )
