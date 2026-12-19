"""Classical explainable lane-marking & leading-vehicle edge detector with temporal EMA smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .utils import FRAME_H, FRAME_W, HORIZON_Y, LANE_WIDTH_METERS


@dataclass
class FrameDetection:
    annotated_bgr: np.ndarray
    both_lanes_raw: bool
    both_lanes_smoothed: bool
    lateral_offset_m: float
    departure_warning: bool
    vehicle_box: Optional[Tuple[int, int, int, int]]


class RingRoadLaneTracker:
    """Grayscale+Blur -> Adaptive Canny -> Trapezoidal ROI -> HoughLinesP -> EMA Lane & Offset Tracker."""

    def __init__(self, ema_alpha: float = 0.45, departure_thresh_m: float = 0.38) -> None:
        self.ema_alpha = ema_alpha
        self.departure_thresh_m = departure_thresh_m
        self.left_fit: Optional[np.ndarray] = None   # [slope_dx_dy, intercept_x0] as x = m*y + b
        self.right_fit: Optional[np.ndarray] = None

    @staticmethod
    def _trapezoid_mask() -> np.ndarray:
        mask = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
        poly = np.array(
            [
                [35, FRAME_H - 1],
                [245, HORIZON_Y + 16],
                [395, HORIZON_Y + 16],
                [605, FRAME_H - 1],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [poly], 255)
        return mask

    @staticmethod
    def _detect_leading_vehicle(gray: np.ndarray, lane_center_x: int) -> Optional[Tuple[int, int, int, int]]:
        """Detect high-density horizontal Sobel edges + taillight symmetry inside central ego corridor."""
        y_top, y_bot = HORIZON_Y + 20, FRAME_H - 70
        x_l = max(80, lane_center_x - 85)
        x_r = min(FRAME_W - 80, lane_center_x + 85)
        roi = gray[y_top:y_bot, x_l:x_r]

        gy = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3))
        _, bw = cv2.threshold(np.clip(gy, 0, 255).astype(np.uint8), 55, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 7))
        closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_area = 0
        for cnt in contours:
            bx, by, bw_c, bh_c = cv2.boundingRect(cnt)
            area = bw_c * bh_c
            if bw_c >= 36 and bh_c >= 22 and area > best_area:
                best_area = area
                best_box = (x_l + bx, y_top + by, bw_c, bh_c)
        return best_box

    def process_frame(self, frame_bgr: np.ndarray, mode_label: str, frame_idx: int) -> FrameDetection:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.1)

        # Automatic median-guided Canny thresholds for day vs night illumination
        med = float(np.median(blurred[HORIZON_Y:, :]))
        low_t = int(max(24, 0.55 * med))
        high_t = int(max(68, 1.35 * med))
        edges = cv2.Canny(blurred, low_t, high_t)

        roi_mask = self._trapezoid_mask()
        masked_edges = cv2.bitwise_and(edges, roi_mask)

        lines = cv2.HoughLinesP(
            masked_edges, rho=1.0, theta=np.pi / 180.0, threshold=20, minLineLength=20, maxLineGap=38
        )

        left_pts_x, left_pts_y, left_w = [], [], []
        right_pts_x, right_pts_y, right_w = [], [], []

        if lines is not None:
            for seg in lines.reshape(-1, 4):
                x1, y1, x2, y2 = map(float, seg)
                dy = y2 - y1
                dx = x2 - x1
                if abs(dy) < 6.0:
                    continue
                slope_yx = dy / (dx + 1e-6)
                length = float(np.hypot(dx, dy))
                mid_x = 0.5 * (x1 + x2)
                # Reject near-horizontal bumper/vehicle lines and far outer adjacent lane lines
                if -1.85 <= slope_yx <= -0.42 and mid_x < FRAME_W * 0.56:
                    left_pts_x.extend([x1, x2])
                    left_pts_y.extend([y1, y2])
                    left_w.extend([length, length])
                elif 0.42 <= slope_yx <= 1.85 and mid_x > FRAME_W * 0.44:
                    right_pts_x.extend([x1, x2])
                    right_pts_y.extend([y1, y2])
                    right_w.extend([length, length])

        raw_left = np.polyfit(left_pts_y, left_pts_x, 1, w=left_w) if len(left_pts_y) >= 4 else None
        raw_right = np.polyfit(right_pts_y, right_pts_x, 1, w=right_w) if len(right_pts_y) >= 4 else None
        both_raw = (raw_left is not None) and (raw_right is not None)

        if raw_left is not None:
            self.left_fit = raw_left if self.left_fit is None else (
                self.ema_alpha * raw_left + (1.0 - self.ema_alpha) * self.left_fit
            )
        if raw_right is not None:
            self.right_fit = raw_right if self.right_fit is None else (
                self.ema_alpha * raw_right + (1.0 - self.ema_alpha) * self.right_fit
            )

        both_smoothed = (self.left_fit is not None) and (self.right_fit is not None)
        vis = frame_bgr.copy()
        offset_m = 0.0
        lane_mid_top = FRAME_W // 2

        if both_smoothed:
            y_bot = float(FRAME_H - 1)
            y_top = float(HORIZON_Y + 28)
            xl_bot = int(round(np.polyval(self.left_fit, y_bot)))
            xl_top = int(round(np.polyval(self.left_fit, y_top)))
            xr_bot = int(round(np.polyval(self.right_fit, y_bot)))
            xr_top = int(round(np.polyval(self.right_fit, y_top)))
            lane_mid_top = (xl_top + xr_top) // 2

            lane_width_px = max(120.0, float(xr_bot - xl_bot))
            lane_center_px = 0.5 * (xl_bot + xr_bot)
            # Positive offset_m means camera center (FRAME_W/2) is right of lane center
            offset_m = ((FRAME_W * 0.5) - lane_center_px) * (LANE_WIDTH_METERS / lane_width_px)

            corridor = np.zeros_like(vis)
            is_warn = abs(offset_m) >= self.departure_thresh_m
            fill_col = (40, 75, 220) if is_warn else (75, 195, 85)
            poly = np.array([[xl_bot, int(y_bot)], [xl_top, int(y_top)], [xr_top, int(y_top)], [xr_bot, int(y_bot)]])
            cv2.fillPoly(corridor, [poly], fill_col)
            vis = cv2.addWeighted(vis, 0.76, corridor, 0.24, 0)
            cv2.line(vis, (xl_bot, int(y_bot)), (xl_top, int(y_top)), (60, 240, 255), 4, cv2.LINE_AA)
            cv2.line(vis, (xr_bot, int(y_bot)), (xr_top, int(y_top)), (60, 240, 255), 4, cv2.LINE_AA)

        vbox = self._detect_leading_vehicle(gray, lane_mid_top)
        if vbox is not None:
            vx, vy, vw, vh = vbox
            cv2.rectangle(vis, (vx, vy), (vx + vw, vy + vh), (255, 185, 40), 2)
            cv2.putText(vis, "VEHICLE EDGE", (vx, vy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 210, 75), 1, cv2.LINE_AA)

        is_warn = abs(offset_m) >= self.departure_thresh_m
        cv2.rectangle(vis, (0, 0), (FRAME_W, 38), (22, 25, 32), -1)
        direction = "RIGHT" if offset_m > 0 else "LEFT"
        cv2.putText(
            vis,
            f"{mode_label} F{frame_idx:02d} | Center Offset: {offset_m:+.2f}m ({direction})",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )
        badge_col = (38, 52, 230) if is_warn else (55, 170, 75)
        badge_txt = "LANE DEPARTURE WARNING!" if is_warn else "LANE CENTERED"
        cv2.rectangle(vis, (392, 6), (628, 32), badge_col, -1)
        cv2.putText(vis, badge_txt, (402, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        return FrameDetection(
            annotated_bgr=vis,
            both_lanes_raw=both_raw,
            both_lanes_smoothed=both_smoothed,
            lateral_offset_m=float(offset_m),
            departure_warning=is_warn,
            vehicle_box=vbox,
        )
