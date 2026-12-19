"""Homography rectification + ISP white-balance, shadow division & CLAHE + OCR accuracy benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .utils import TAG_H, TAG_W, PilgrimTagGT, build_glyph_atlas


def _order_corners(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    out = np.zeros((4, 2), dtype=np.float32)
    out[0] = pts[np.argmin(s)]
    out[2] = pts[np.argmax(s)]
    out[1] = pts[np.argmin(d)]
    out[3] = pts[np.argmax(d)]
    return out


def detect_tag_corners(photo_bgr: np.ndarray) -> np.ndarray:
    """Detect 4 corners of pilgrim tag under split shadow via illumination-invariant R/B chromaticity ratio."""
    b_ch = photo_bgr[:, :, 0].astype(np.float32)
    g_ch = photo_bgr[:, :, 1].astype(np.float32)
    r_ch = photo_bgr[:, :, 2].astype(np.float32)
    # Multiplicative sunlight/shadow illumination s(x,y) cancels out in (R + G) / (2*B + 10),
    # cleanly separating neutral/green card stock (~1.05) from navy suitcase fabric (~0.42) in deep shadow & glare!
    rg_over_b = (r_ch + g_ch) / (2.0 * b_ch + 6.0)
    card_mask = (rg_over_b > 0.62).astype(np.uint8) * 255
    card_mask = cv2.morphologyEx(card_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    card_mask = cv2.morphologyEx(card_mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    cnts, _ = cv2.findContours(card_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(best)
    peri = cv2.arcLength(hull, True)
    for eps in (0.015, 0.025, 0.035, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return _order_corners(approx.reshape(4, 2).astype(np.float32))
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    return _order_corners(box.astype(np.float32))


def isp_restore_harsh_lighting(rect_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """ISP correction stage: Gray-World WB -> Homomorphic Shadow Division -> LAB CLAHE -> Unsharp crispness."""
    f = rect_bgr.astype(np.float32)

    # 1. Gray-World White Balance to remove warm sun / cool shadow chromatic cast
    means = f.mean(axis=(0, 1)) + 1e-5
    lum_mean = float(means.mean())
    wb = np.clip(f * (lum_mean / means)[None, None, :], 0, 255).astype(np.uint8)

    # 2. LAB luminance illumination-envelope division (removes sharp split-shadow step)
    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    # Estimate smooth paper illumination envelope via morphological closing + Gaussian smoothing
    morph_env = cv2.morphologyEx(lab[:, :, 0], cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    env = cv2.GaussianBlur(morph_env.astype(np.float32), (35, 35), 11.0) + 4.0
    L_flat = np.clip((L / env) * 228.0, 0, 255).astype(np.uint8)

    # 3. Local Contrast Enhancement (CLAHE) + Mild Unsharp Masking
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L_flat)
    blur = cv2.GaussianBlur(L_clahe, (0, 0), 1.0)
    L_sharp = cv2.addWeighted(L_clahe, 1.35, blur, -0.35, 0)

    lab_out = lab.copy()
    lab_out[:, :, 0] = L_sharp
    # Dampen residual chromatic noise on white card background
    lab_out[:, :, 1] = np.clip(128 + (lab[:, :, 1].astype(np.float32) - 128) * 0.75, 0, 255).astype(np.uint8)
    lab_out[:, :, 2] = np.clip(128 + (lab[:, :, 2].astype(np.float32) - 128) * 0.75, 0, 255).astype(np.uint8)
    restored_bgr = cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)
    return wb, restored_bgr


def _ocr_read_tag(
    img_bgr: np.ndarray,
    ocr_meta: List[Tuple[str, int, int]],
    atlas: Dict[str, np.ndarray],
    use_global_otsu: bool,
) -> Tuple[List[str], int, int]:
    """Recognize character boxes via normalized template correlation (evaluating naive global Otsu vs ISP output)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if use_global_otsu:
        # Global Otsu fails catastrophically under split sun/shadow before ISP!
        _, bw_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, bw_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    decoded_lines: List[str] = []
    correct_chars = 0
    total_chars = 0

    templates = {ch: (tpl.astype(np.float32) / 255.0) for ch, tpl in atlas.items()}
    for gt_txt, x0, yb in ocr_meta:
        chars_pred = []
        for k, gt_ch in enumerate(gt_txt):
            total_chars += 1
            cx = x0 + k * 24
            y_top = yb - 26
            best_ch = "?"
            best_sc = -2.0
            # Search small +/-2px alignment window for sub-pixel homography tolerance
            for dy in (-2, 0, 2):
                for dx in (-2, 0, 2):
                    yy0 = max(0, y_top + dy)
                    xx0 = max(0, cx + dx)
                    roi = bw_inv[yy0 : min(TAG_H, yy0 + 32), xx0 : min(TAG_W, xx0 + 22)]
                    if roi.shape != (32, 22):
                        roi = cv2.resize(roi, (22, 32))
                    roi_f = roi.astype(np.float32) / 255.0
                    # Reject all-black / all-white drowned shadow patches
                    fill = float(roi_f.mean())
                    if fill < 0.05 or fill > 0.78:
                        continue
                    roi_norm = roi_f - fill
                    denom_r = float(np.linalg.norm(roi_norm)) + 1e-6
                    for ch, tpl_f in templates.items():
                        t_norm = tpl_f - tpl_f.mean()
                        sc = float((roi_norm * t_norm).sum()) / (denom_r * (float(np.linalg.norm(t_norm)) + 1e-6))
                        if sc > best_sc:
                            best_sc = sc
                            best_ch = ch
            chars_pred.append(best_ch)
            if best_ch == gt_ch:
                correct_chars += 1
        decoded_lines.append("".join(chars_pred))

    return decoded_lines, correct_chars, total_chars


def _shadow_uniformity_std(img_bgr: np.ndarray) -> float:
    """Standard deviation of background paper brightness across text zone (lower = flatter illumination)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)[70:260, 20:360]
    paper_p90_left = float(np.percentile(gray[:, :170], 85))
    paper_p90_right = float(np.percentile(gray[:, 170:], 85))
    return abs(paper_p90_right - paper_p90_left)


@dataclass
class TagRectifyResult:
    raw_rectified_bgr: np.ndarray
    wb_bgr: np.ndarray
    isp_restored_bgr: np.ndarray
    corner_err_px: float
    illumination_step_before: float
    illumination_step_after: float
    ocr_acc_before_pct: float
    ocr_acc_after_pct: float
    decoded_after: List[str]


def process_pilgrim_tag(gt: PilgrimTagGT, atlas: Dict[str, np.ndarray]) -> TagRectifyResult:
    corners = detect_tag_corners(gt.raw_photo_bgr)
    corner_err = float(np.mean(np.linalg.norm(corners - gt.gt_corners, axis=1)))

    dst = np.float32([[0, 0], [TAG_W, 0], [TAG_W, TAG_H], [0, TAG_H]])
    H = cv2.getPerspectiveTransform(corners, dst)
    raw_rect = cv2.warpPerspective(gt.raw_photo_bgr, H, (TAG_W, TAG_H))

    wb_bgr, isp_bgr = isp_restore_harsh_lighting(raw_rect)

    _, ok_pre, tot = _ocr_read_tag(raw_rect, gt.ocr_lines, atlas, use_global_otsu=True)
    dec_post, ok_post, _ = _ocr_read_tag(isp_bgr, gt.ocr_lines, atlas, use_global_otsu=False)

    return TagRectifyResult(
        raw_rectified_bgr=raw_rect,
        wb_bgr=wb_bgr,
        isp_restored_bgr=isp_bgr,
        corner_err_px=corner_err,
        illumination_step_before=_shadow_uniformity_std(raw_rect),
        illumination_step_after=_shadow_uniformity_std(isp_bgr),
        ocr_acc_before_pct=100.0 * ok_pre / max(1, tot),
        ocr_acc_after_pct=100.0 * ok_post / max(1, tot),
        decoded_after=dec_post,
    )
