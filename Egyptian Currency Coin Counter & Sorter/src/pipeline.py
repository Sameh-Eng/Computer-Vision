"""Classical CV pipeline for Egyptian Currency Coin Counter & Sorter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .utils import COIN_SPECS, GroundTruthScene, REFERENCE_SIZE_MM


@dataclass
class DetectedCoin:
    """Detected and classified coin attributes."""

    cx: float
    cy: float
    radius_px: float
    diameter_mm: float
    denom_hybrid: str
    denom_size_only: str
    value_egp: float
    sat_core: float
    sat_ring: float
    hole_contrast: float


@dataclass
class ScenePrediction:
    """Full pipeline output for a single overhead coin image."""

    scene_name: str
    mm_per_pixel: float
    ref_side_px: float
    ref_box: np.ndarray
    coins: List[DetectedCoin]
    blurred_gray: np.ndarray
    ref_mask: np.ndarray

    @property
    def predicted_total_egp(self) -> float:
        return round(sum(c.value_egp for c in self.coins), 2)


def detect_reference_square(
    image_bgr: np.ndarray, ref_size_mm: float = REFERENCE_SIZE_MM
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Detect the 30.0 mm matte-black calibration square and compute mm_per_pixel."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0.9)

    # Calibration square is matte black (~32) against bright studio surface (~228)
    _, binary = cv2.threshold(smooth, 105, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    best_rect = None
    best_score = -1.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 3500:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        if rw < 20 or rh < 20:
            continue
        aspect = min(rw, rh) / max(rw, rh)
        rect_area = rw * rh
        solidity = area / max(rect_area, 1e-6)

        if 4 <= len(approx) <= 6 and aspect > 0.88 and solidity > 0.88:
            score = solidity * aspect * np.sqrt(area)
            if score > best_score:
                best_score = score
                best_rect = rect

    if best_rect is None:
        raise RuntimeError("Calibration reference square (30.0 mm) not found in frame.")

    (_, _), (rw, rh), _ = best_rect
    # +0.5 px compensates discrete contour boundary pixel centers to exact geometric edge
    ref_side_px = 0.5 * (rw + rh) + 0.5
    mm_per_pixel = ref_size_mm / ref_side_px
    ref_box = cv2.boxPoints(best_rect).astype(np.float32)
    return mm_per_pixel, ref_side_px, ref_box, binary


def _refine_circle_rim(
    gray: np.ndarray, cx: float, cy: float, r_init: float
) -> Tuple[float, float, float]:
    """Subpixel least-squares rim refinement around a HoughCircles detection."""
    h, w = gray.shape
    angles = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False, dtype=np.float32)
    cos_t = np.cos(angles)
    sin_t = np.sin(angles)

    offsets = np.linspace(-5.5, 5.5, 45, dtype=np.float32)
    radii_grid = r_init + offsets[None, :]  # (1, 45)

    xs = cx + cos_t[:, None] * radii_grid
    ys = cy + sin_t[:, None] * radii_grid

    if xs.min() < 2 or xs.max() >= w - 2 or ys.min() < 2 or ys.max() >= h - 2:
        return cx, cy, r_init

    sampled = cv2.remap(
        gray.astype(np.float32),
        xs.astype(np.float32),
        ys.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
    )
    # Outward radial derivative: coin outer rim transitions from dark bevel to bright desk
    grad = np.gradient(sampled, offsets, axis=1)
    peak_idx = np.argmax(grad, axis=1)
    peak_r = r_init + offsets[peak_idx]
    peak_strength = grad[np.arange(len(angles)), peak_idx]

    # Reject outlier rays (e.g., shadow side anomalies) using median absolute deviation
    valid = peak_strength > np.percentile(peak_strength, 20)
    med_r = np.median(peak_r[valid])
    inliers = valid & (np.abs(peak_r - med_r) < 2.2)
    if np.count_nonzero(inliers) < 24:
        return cx, cy, float(med_r)

    # Fit r(theta) = r_true + dx*cos(theta) + dy*sin(theta)
    A = np.column_stack([cos_t[inliers], sin_t[inliers], np.ones(np.count_nonzero(inliers))])
    sol, _, _, _ = np.linalg.lstsq(A, peak_r[inliers], rcond=None)
    dx, dy, r_refined = float(sol[0]), float(sol[1]), float(sol[2])
    return cx + dx, cy + dy, r_refined


def classify_coin(
    image_bgr: np.ndarray,
    gray: np.ndarray,
    cx: float,
    cy: float,
    r_px: float,
    mm_per_pixel: float,
    bg_gray_median: float,
) -> DetectedCoin:
    """Classify denomination via size-only binning and hybrid HSV + radial core/ring texture."""
    diameter_mm = 2.0 * r_px * mm_per_pixel

    # 1. Baseline size-only nearest diameter binning
    denom_size_only = min(
        COIN_SPECS.keys(),
        key=lambda k: abs(diameter_mm - COIN_SPECS[k]["diameter_mm"]),
    )

    # 2. Stretch Goal: Concentric radial HSV color & hole/core/ring texture inspection
    h, w = gray.shape
    pad = int(np.ceil(r_px + 2))
    x0, x1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)
    y0, y1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)

    patch_bgr = image_bgr[y0:y1, x0:x1]
    patch_gray = gray[y0:y1, x0:x1].astype(np.float32)
    patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    u = np.hypot(xx - cx, yy - cy) / max(r_px, 1.0)

    hole_zone = u <= 0.16
    core_zone = (u >= 0.27) & (u <= 0.54)
    ring_zone = (u >= 0.69) & (u <= 0.87)

    gray_hole = float(np.mean(patch_gray[hole_zone])) if np.any(hole_zone) else 0.0
    gray_ring = float(np.mean(patch_gray[ring_zone])) if np.any(ring_zone) else 0.0
    sat_core = float(np.mean(patch_hsv[:, :, 1][core_zone])) if np.any(core_zone) else 0.0
    sat_ring = float(np.mean(patch_hsv[:, :, 1][ring_zone])) if np.any(ring_zone) else 0.0

    hole_contrast = gray_hole - gray_ring
    bimetallic_delta = sat_core - sat_ring

    # Hybrid physical diameter + radial appearance decision
    is_holed_silver = (
        hole_contrast > 22.0
        and abs(gray_hole - bg_gray_median) < 32.0
        and sat_ring < 55.0
    )
    is_bimetallic = bimetallic_delta > 45.0 and sat_core > 75.0 and sat_ring < 60.0
    is_solid_brass = sat_core > 75.0 and sat_ring > 75.0 and abs(bimetallic_delta) < 40.0

    if is_holed_silver and diameter_mm < 22.8:
        denom_hybrid = "25pt"
    elif is_bimetallic and diameter_mm > 23.2:
        denom_hybrid = "1EGP"
    elif is_solid_brass and 21.8 <= diameter_mm <= 25.2:
        denom_hybrid = "50pt"
    else:
        # Soft multi-cue fallback combining physical radius likelihood + radial signature
        scores = {
            "25pt": -((diameter_mm - 21.0) ** 2) / 0.8 + 0.04 * hole_contrast - 0.02 * sat_ring,
            "50pt": -((diameter_mm - 23.5) ** 2) / 0.8 + 0.02 * (sat_core + sat_ring) * 0.5,
            "1EGP": -((diameter_mm - 25.0) ** 2) / 0.8 + 0.03 * bimetallic_delta,
        }
        denom_hybrid = max(scores, key=scores.get)

    return DetectedCoin(
        cx=cx,
        cy=cy,
        radius_px=r_px,
        diameter_mm=diameter_mm,
        denom_hybrid=denom_hybrid,
        denom_size_only=denom_size_only,
        value_egp=float(COIN_SPECS[denom_hybrid]["value_egp"]),
        sat_core=sat_core,
        sat_ring=sat_ring,
        hole_contrast=hole_contrast,
    )


def process_coin_scene(image_bgr: np.ndarray, scene_name: str = "scene") -> ScenePrediction:
    """Run full reference-calibrated HoughCircles + radial HSV coin counter pipeline."""
    mm_per_pixel, ref_side_px, ref_box, ref_mask = detect_reference_square(image_bgr)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    bg_median = float(np.median(gray))

    # Mask out the reference calibration square before circle detection
    clean_gray = gray.copy()
    expanded_box = ref_box.copy()
    ref_center = np.mean(ref_box, axis=0)
    expanded_box = ref_center + 1.22 * (ref_box - ref_center)
    cv2.fillConvexPoly(clean_gray, expanded_box.astype(np.int32), int(round(bg_median)))

    blurred = cv2.GaussianBlur(clean_gray, (9, 9), 1.8)

    # Physical diameter bounds: [17.8 mm, 28.4 mm] -> radius in pixels
    min_radius = max(12, int(round(8.9 / mm_per_pixel)))
    max_radius = int(round(14.2 / mm_per_pixel))
    min_dist = int(round(18.2 / mm_per_pixel))

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=min_dist,
        param1=90,
        param2=25,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    detected_coins: List[DetectedCoin] = []
    if circles is not None:
        raw_circles = circles[0]
        # Sort left-to-right for deterministic ordering
        raw_circles = raw_circles[np.argsort(raw_circles[:, 0])]

        for c in raw_circles:
            cx_init, cy_init, r_init = float(c[0]), float(c[1]), float(c[2])
            cx_ref, cy_ref, r_ref = _refine_circle_rim(clean_gray, cx_init, cy_init, r_init)

            # Verify interior ring differs from plain background (reject phantom circles)
            yy, xx = np.ogrid[: gray.shape[0], : gray.shape[1]]
            ring_m = (np.hypot(xx - cx_ref, yy - cy_ref) <= 0.85 * r_ref) & (
                np.hypot(xx - cx_ref, yy - cy_ref) >= 0.35 * r_ref
            )
            if not np.any(ring_m):
                continue
            if abs(float(np.mean(clean_gray[ring_m])) - bg_median) < 16.0:
                continue

            # Non-maximum duplicate suppression
            if any(
                np.hypot(cx_ref - prev.cx, cy_ref - prev.cy) < 0.75 * (r_ref + prev.radius_px)
                for prev in detected_coins
            ):
                continue

            coin = classify_coin(
                image_bgr, gray, cx_ref, cy_ref, r_ref, mm_per_pixel, bg_median
            )
            detected_coins.append(coin)

    return ScenePrediction(
        scene_name=scene_name,
        mm_per_pixel=mm_per_pixel,
        ref_side_px=ref_side_px,
        ref_box=ref_box,
        coins=detected_coins,
        blurred_gray=blurred,
        ref_mask=ref_mask,
    )


def evaluate_predictions(
    gt_scenes: List[GroundTruthScene], predictions: List[ScenePrediction]
) -> Dict[str, object]:
    """Compute detection F1, classification accuracy, diameter MAE, and EGP value accuracy."""
    tp, fp, fn = 0, 0, 0
    correct_hybrid = 0
    correct_size_only = 0
    diam_errors: List[float] = []
    scale_errors_pct: List[float] = []
    per_scene_rows: List[Dict[str, object]] = []

    for gt, pred in zip(gt_scenes, predictions):
        scale_err = abs(pred.mm_per_pixel - gt.mm_per_pixel) / gt.mm_per_pixel * 100.0
        scale_errors_pct.append(scale_err)

        matched_pred = set()
        scene_tp = 0
        scene_hybrid_ok = 0

        for gt_coin in gt.coins:
            best_idx = None
            best_dist = float("inf")
            for idx, p_coin in enumerate(pred.coins):
                if idx in matched_pred:
                    continue
                dist = float(np.hypot(gt_coin.cx - p_coin.cx, gt_coin.cy - p_coin.cy))
                if dist < 0.45 * gt_coin.radius_px and dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx is not None:
                matched_pred.add(best_idx)
                tp += 1
                scene_tp += 1
                p_coin = pred.coins[best_idx]
                diam_errors.append(abs(p_coin.diameter_mm - gt_coin.diameter_mm))
                if p_coin.denom_hybrid == gt_coin.denom:
                    correct_hybrid += 1
                    scene_hybrid_ok += 1
                if p_coin.denom_size_only == gt_coin.denom:
                    correct_size_only += 1
            else:
                fn += 1

        scene_fp = len(pred.coins) - len(matched_pred)
        fp += scene_fp

        per_scene_rows.append(
            {
                "scene": gt.name,
                "gt_count": len(gt.coins),
                "pred_count": len(pred.coins),
                "gt_egp": gt.total_egp,
                "pred_egp": pred.predicted_total_egp,
                "mm_per_px_gt": gt.mm_per_pixel,
                "mm_per_px_pred": pred.mm_per_pixel,
                "scene_acc": (scene_hybrid_ok / max(scene_tp, 1)) * 100.0,
            }
        )

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-9)

    return {
        "total_gt_coins": tp + fn,
        "total_pred_coins": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hybrid_accuracy_pct": (correct_hybrid / max(tp, 1)) * 100.0,
        "size_only_accuracy_pct": (correct_size_only / max(tp, 1)) * 100.0,
        "diameter_mae_mm": float(np.mean(diam_errors)) if diam_errors else 0.0,
        "scale_error_pct": float(np.mean(scale_errors_pct)) if scale_errors_pct else 0.0,
        "total_gt_egp": round(sum(s.total_egp for s in gt_scenes), 2),
        "total_pred_egp": round(sum(p.predicted_total_egp for p in predictions), 2),
        "per_scene": per_scene_rows,
    }


def annotate_scene_prediction(image_bgr: np.ndarray, pred: ScenePrediction) -> np.ndarray:
    """Draw color-coded coin rings, physical diameters, reference calibration, and HUD banner."""
    vis = image_bgr.copy()

    # Reference square outline
    box_i32 = pred.ref_box.astype(np.int32)
    cv2.polylines(vis, [box_i32], True, (255, 195, 0), 2, cv2.LINE_AA)
    rx = int(np.min(box_i32[:, 0]))
    ry = int(np.max(box_i32[:, 1])) + 20
    if ry > vis.shape[0] - 18:
        ry = int(np.min(box_i32[:, 1])) - 10
    cv2.putText(
        vis,
        f"30mm REF ({pred.mm_per_pixel:.4f} mm/px)",
        (max(10, rx - 10), ry),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (170, 85, 0),
        2,
        cv2.LINE_AA,
    )

    denom_colors = {
        "1EGP": (35, 165, 45),   # Green
        "50pt": (0, 140, 235),   # Amber-Gold
        "25pt": (205, 85, 35),   # Steel-Blue
    }

    counts = {"1EGP": 0, "50pt": 0, "25pt": 0}
    for coin in pred.coins:
        counts[coin.denom_hybrid] += 1
        color = denom_colors[coin.denom_hybrid]
        cx_i, cy_i = int(round(coin.cx)), int(round(coin.cy))
        r_i = int(round(coin.radius_px))

        cv2.circle(vis, (cx_i, cy_i), r_i, color, 3, cv2.LINE_AA)
        cv2.circle(vis, (cx_i, cy_i), 3, (20, 20, 20), -1, cv2.LINE_AA)

        label = f"{coin.denom_hybrid} ({coin.diameter_mm:.1f}mm)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        lx = int(np.clip(cx_i - tw // 2, 6, vis.shape[1] - tw - 8))
        ly = cy_i - r_i - 8 if cy_i - r_i > 48 else cy_i + r_i + th + 10

        cv2.rectangle(vis, (lx - 4, ly - th - 4), (lx + tw + 4, ly + 4), (252, 252, 252), -1)
        cv2.rectangle(vis, (lx - 4, ly - th - 4), (lx + tw + 4, ly + 4), color, 1)
        cv2.putText(
            vis, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (20, 20, 20), 1, cv2.LINE_AA
        )

    # Top summary header bar
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (vis.shape[1], 42), (24, 30, 38), -1)
    cv2.addWeighted(overlay, 0.88, vis, 0.12, 0, vis)

    summary = (
        f"{pred.scene_name} | Coins: {len(pred.coins)} "
        f"[1EGP:{counts['1EGP']}  50pt:{counts['50pt']}  25pt:{counts['25pt']}] | "
        f"Total: {pred.predicted_total_egp:.2f} EGP"
    )
    cv2.putText(
        vis, summary, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 248, 250), 2, cv2.LINE_AA
    )
    return vis
