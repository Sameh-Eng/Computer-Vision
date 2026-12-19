"""Planar reference-card homography calibration, Otsu+GrabCut segmentation, mm sizing & HSV ripeness grading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .utils import PX_PER_MM_CANON, REF_CARD_MM, WORKPLANE_H, WORKPLANE_W, ProduceTrayGT


@dataclass
class MeasuredProduce:
    major_mm: float
    minor_mm: float
    volume_cm3: float
    ripeness_pred: str
    center_px: Tuple[float, float]


@dataclass
class TrayInspectionResult:
    annotated_bgr: np.ndarray
    seg_mask: np.ndarray
    measured_items: List[MeasuredProduce]
    seg_iou_pct: float
    dim_mae_mm: float
    dim_mape_pct: float
    grade_matches: int


def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]   # TL
    ordered[2] = pts[np.argmax(s)]   # BR
    ordered[1] = pts[np.argmin(d)]   # TR
    ordered[3] = pts[np.argmax(d)]   # BL
    return ordered


def _classify_ripeness_hsv(bgr_crop: np.ndarray, mask_crop: np.ndarray) -> str:
    """Classify produce ripeness stage from masked median HSV hue & saturation."""
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    pix = hsv[mask_crop > 0]
    if len(pix) == 0:
        return "Grade B Turning"
    # OpenCV Hue in [0..179]: Deep Red wraps around 0..10 or 168..179; Orange/Amber 11..28; Green 35..85
    h_vals = pix[:, 0].astype(np.float32)
    # Unwrap near-180 reds to negative so median around 0 is clean
    h_unwrapped = np.where(h_vals > 150.0, h_vals - 180.0, h_vals)
    med_h = float(np.median(h_unwrapped))
    if med_h >= 32.0:
        return "Unripe"
    elif med_h >= 10.5:
        return "Grade B Turning"
    return "Grade A Ripe"


def inspect_produce_tray(tray: ProduceTrayGT) -> TrayInspectionResult:
    """Rectify plane using 50x50mm reference card, segment produce with Otsu+GrabCut, measure mm & grade."""
    img = tray.warped_bgr
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Detect matte-black 50x50mm fiducial square on left side of tray
    _, dark_bw = cv2.threshold(gray, 65, 255, cv2.THRESH_BINARY_INV)
    dark_bw = cv2.morphologyEx(dark_bw, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(dark_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    card_cnt = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(card_cnt, True)
    approx = cv2.approxPolyDP(card_cnt, 0.03 * peri, True)
    if len(approx) == 4:
        card_quad = _order_quad_corners(approx.reshape(4, 2).astype(np.float32))
    else:
        box = cv2.boxPoints(cv2.minAreaRect(card_cnt))
        card_quad = _order_quad_corners(box.astype(np.float32))

    # Map detected 50x50mm card corners back to canonical metric plane (140x140 px @ 2.80 px/mm)
    c_x0, c_y0 = 38.0, 42.0
    c_side = REF_CARD_MM * PX_PER_MM_CANON
    dst_card = np.float32(
        [[c_x0, c_y0], [c_x0 + c_side, c_y0], [c_x0 + c_side, c_y0 + c_side], [c_x0, c_y0 + c_side]]
    )
    H_rect = cv2.getPerspectiveTransform(card_quad, dst_card)
    rect_bgr = cv2.warpPerspective(img, H_rect, (WORKPLANE_W, WORKPLANE_H), borderValue=(232, 234, 236))

    # 2. Segment produce on rectified metric plane (exclude calibration card zone)
    hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
    # Produce has strong chromatic saturation vs neutral inspection mat (S < 20)
    _, sat_otsu = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sat_otsu[: int(c_y0 + c_side + 14), : int(c_x0 + c_side + 14)] = 0
    sat_otsu = cv2.morphologyEx(sat_otsu, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    # Refine foreground mask via GrabCut initialized from Otsu saturation mask
    gc_mask = np.full((WORKPLANE_H, WORKPLANE_W), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[:12, :] = cv2.GC_BGD; gc_mask[-12:, :] = cv2.GC_BGD
    gc_mask[:, :12] = cv2.GC_BGD; gc_mask[:, -12:] = cv2.GC_BGD
    gc_mask[: int(c_y0 + c_side + 12), : int(c_x0 + c_side + 12)] = cv2.GC_BGD
    eroded_fg = cv2.erode(sat_otsu, np.ones((7, 7), np.uint8))
    gc_mask[sat_otsu > 0] = cv2.GC_PR_FGD
    gc_mask[eroded_fg > 0] = cv2.GC_FGD

    bgd_m = np.zeros((1, 65), np.float64)
    fgd_m = np.zeros((1, 65), np.float64)
    cv2.grabCut(rect_bgr, gc_mask, None, bgd_m, fgd_m, 3, cv2.GC_INIT_WITH_MASK)
    seg_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    seg_mask = cv2.morphologyEx(seg_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    inter = float(np.logical_and(seg_mask > 0, tray.gt_mask_rectified > 0).sum())
    union = float(np.logical_or(seg_mask > 0, tray.gt_mask_rectified > 0).sum())
    iou_pct = 100.0 * inter / max(union, 1.0)

    # 3. Back-project fitted ellipse major/minor axes -> millimeters + prolate spheroid volume + ripeness
    vis = rect_bgr.copy()
    cv2.rectangle(
        vis, (int(c_x0), int(c_y0)), (int(c_x0 + c_side), int(c_y0 + c_side)), (55, 225, 95), 2
    )
    cv2.putText(vis, "CALIB: 2.80 px/mm", (int(c_x0), int(c_y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 130, 50), 1)

    p_cnts, _ = cv2.findContours(seg_mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    measured: List[MeasuredProduce] = []
    for c in p_cnts:
        if cv2.contourArea(c) < 600 or len(c) < 8:
            continue
        (cx, cy), (w_ax, h_ax), ang = cv2.fitEllipse(c)
        maj_px = max(w_ax, h_ax)
        min_px = min(w_ax, h_ax)
        maj_mm = float(maj_px / PX_PER_MM_CANON)
        min_mm = float(min_px / PX_PER_MM_CANON)
        # Prolate ellipsoid volume V = (4/3)*pi*(a)*(b^2) in cm^3
        vol_cm3 = (4.0 / 3.0) * np.pi * (0.5 * maj_mm / 10.0) * ((0.5 * min_mm / 10.0) ** 2)

        bx, by, bw, bh = cv2.boundingRect(c)
        single_m = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(single_m, [c - np.array([[[bx, by]]])], -1, 255, -1)
        single_m = cv2.erode(single_m, np.ones((5, 5), np.uint8))  # inner core avoids edge anti-aliasing
        grade = _classify_ripeness_hsv(rect_bgr[by : by + bh, bx : bx + bw], single_m)

        measured.append(MeasuredProduce(maj_mm, min_mm, float(vol_cm3), grade, (float(cx), float(cy))))

        g_col = (35, 165, 55) if "Grade A" in grade else ((20, 140, 235) if "Grade B" in grade else (140, 90, 40))
        cv2.ellipse(vis, ((cx, cy), (w_ax, h_ax), ang), g_col, 2, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"{maj_mm:.1f}x{min_mm:.1f}mm ({vol_cm3:.1f}cc)",
            (int(cx - 58), int(cy - min_px * 0.5 - 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (20, 25, 30),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            grade,
            (int(cx - 46), int(cy - min_px * 0.5 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            g_col,
            1,
            cv2.LINE_AA,
        )

    # Match each ground-truth item to closest measured specimen
    abs_errs, pct_errs = [], []
    grade_ok = 0
    for gt_it in tray.items:
        gx = gt_it.center_mm[0] * PX_PER_MM_CANON
        gy = gt_it.center_mm[1] * PX_PER_MM_CANON
        best = min(measured, key=lambda m: np.hypot(m.center_px[0] - gx, m.center_px[1] - gy))
        e_maj = abs(best.major_mm - gt_it.major_mm)
        e_min = abs(best.minor_mm - gt_it.minor_mm)
        abs_errs.extend([e_maj, e_min])
        pct_errs.extend([100.0 * e_maj / gt_it.major_mm, 100.0 * e_min / gt_it.minor_mm])
        if best.ripeness_pred == gt_it.ripeness:
            grade_ok += 1

    return TrayInspectionResult(
        annotated_bgr=vis,
        seg_mask=seg_mask,
        measured_items=measured,
        seg_iou_pct=iou_pct,
        dim_mae_mm=float(np.mean(abs_errs)),
        dim_mape_pct=float(np.mean(pct_errs)),
        grade_matches=grade_ok,
    )
