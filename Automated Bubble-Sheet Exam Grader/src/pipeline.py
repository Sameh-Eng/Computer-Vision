"""Fiducial homography rectification, adaptive OMR bubble grading, ambiguity flagging & item facility analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .utils import ANSWER_KEY, FID_CENTERS, N_QUESTIONS, OPTIONS, SHEET_H, SHEET_W, bubble_center


@dataclass
class GradedSheet:
    student_id: str
    score: int
    total_clean_questions: int
    flagged_questions: List[Tuple[int, str]]  # (q_idx, reason: 'MULTI_MARK' | 'BLANK_OR_FAINT')
    needs_manual_review: bool
    predicted_answers: List[int]  # -1 if flagged
    annotated_bgr: np.ndarray


def _locate_four_fiducials(img_bgr: np.ndarray) -> np.ndarray:
    """Detect the 4 dark square corner fiducial markers inside the detected paper sheet."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # First isolate bright paper quadrilateral
    _, paper_bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts_p, _ = cv2.findContours(paper_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    paper_cnt = max(cnts_p, key=cv2.contourArea)
    paper_mask = np.zeros_like(gray)
    cv2.drawContours(paper_mask, [paper_cnt], -1, 255, -1)
    paper_mask = cv2.erode(paper_mask, np.ones((9, 9), np.uint8))

    # Adaptive dark threshold inside paper interior to isolate dark squares & bubbles
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12)
    inv = cv2.bitwise_and(inv, paper_mask)

    cnts, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in cnts:
        area = cv2.contourArea(c)
        if 420 <= area <= 2200:
            bx, by, bw, bh = cv2.boundingRect(c)
            ar = bw / float(max(1, bh))
            solidity = area / float(max(1, bw * bh))
            if 0.68 <= ar <= 1.42 and solidity >= 0.62:
                M = cv2.moments(c)
                if M["m00"] > 0:
                    candidates.append((M["m10"] / M["m00"], M["m01"] / M["m00"], area))

    pts = np.array([[x, y] for x, y, _ in candidates], dtype=np.float32)
    # Order TL, TR, BR, BL by sum and difference of coordinates
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]   # TL
    ordered[2] = pts[np.argmax(s)]   # BR
    ordered[1] = pts[np.argmin(d)]   # TR
    ordered[3] = pts[np.argmax(d)]   # BL
    return ordered


def grade_omr_sheet(
    img_bgr: np.ndarray,
    student_id: str,
    fill_solid_thresh: float = 0.50,
    fill_faint_thresh: float = 0.28,
) -> GradedSheet:
    """Rectify sheet via 4 corner fiducials, measure inner-disc fill ratios, and flag multi/ambiguous marks."""
    src_fids = _locate_four_fiducials(img_bgr)
    H = cv2.getPerspectiveTransform(src_fids, FID_CENTERS)
    rect_bgr = cv2.warpPerspective(img_bgr, H, (SHEET_W, SHEET_H))
    rect_gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)

    # Local adaptive thresholding robust to residual room lighting gradients
    bw_inv = cv2.adaptiveThreshold(
        rect_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 10
    )

    vis = rect_bgr.copy()
    score = 0
    clean_q = 0
    flagged: List[Tuple[int, str]] = []
    preds: List[int] = []

    # Measure fill ratio strictly inside radius=8 px inner disc (excludes outer printed ring radius=12!)
    r_inner = 8
    yy, xx = np.ogrid[-r_inner : r_inner + 1, -r_inner : r_inner + 1]
    disc_mask = (xx * xx + yy * yy <= r_inner * r_inner).astype(np.uint8)
    disc_area = float(disc_mask.sum())

    for q in range(N_QUESTIONS):
        ratios = []
        for opt_i in range(len(OPTIONS)):
            bx, by = bubble_center(q, opt_i)
            patch = bw_inv[by - r_inner : by + r_inner + 1, bx - r_inner : bx + r_inner + 1]
            fill_ratio = float(((patch > 0) * disc_mask).sum()) / disc_area
            ratios.append(fill_ratio)

        solid_opts = [i for i, r in enumerate(ratios) if r >= fill_solid_thresh]
        faint_opts = [i for i, r in enumerate(ratios) if fill_faint_thresh <= r < fill_solid_thresh]

        if len(solid_opts) > 1:
            flagged.append((q, "MULTI_MARK"))
            preds.append(-1)
            for oi in solid_opts:
                bx, by = bubble_center(q, oi)
                cv2.circle(vis, (bx, by), 15, (0, 140, 255), 3, cv2.LINE_AA)
            cv2.putText(vis, "AMBIGUOUS: MULTI", (392, bubble_center(q, 0)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 110, 235), 1)
        elif len(solid_opts) == 0:
            reason = "FAINT_SMUDGE" if len(faint_opts) > 0 else "BLANK"
            flagged.append((q, reason))
            preds.append(-1)
            bx0, by0 = bubble_center(q, 0)
            bx3, _ = bubble_center(q, 3)
            cv2.rectangle(vis, (bx0 - 16, by0 - 15), (bx3 + 16, by0 + 15), (0, 145, 255), 2)
            cv2.putText(vis, f"FLAG: {reason}", (395, by0 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 110, 235), 1)
        else:
            clean_q += 1
            chosen = solid_opts[0]
            preds.append(chosen)
            correct = ANSWER_KEY[q]
            bx, by = bubble_center(q, chosen)
            if chosen == correct:
                score += 1
                cv2.circle(vis, (bx, by), 15, (45, 185, 65), 3, cv2.LINE_AA)
            else:
                cv2.circle(vis, (bx, by), 15, (45, 45, 225), 3, cv2.LINE_AA)
                cx_k, cy_k = bubble_center(q, correct)
                cv2.circle(vis, (cx_k, cy_k), 15, (45, 185, 65), 2, cv2.LINE_AA)

    needs_review = len(flagged) > 0
    banner_col = (20, 115, 235) if needs_review else (42, 145, 62)
    status_str = f"REVIEW REQUIRED ({len(flagged)} flagged)" if needs_review else "GRADED CLEAN"
    cv2.rectangle(vis, (60, 622), (440, 662), banner_col, -1)
    cv2.putText(
        vis,
        f"{student_id}: {score}/{N_QUESTIONS} | {status_str}",
        (72, 647),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return GradedSheet(
        student_id=student_id,
        score=score,
        total_clean_questions=clean_q,
        flagged_questions=flagged,
        needs_manual_review=needs_review,
        predicted_answers=preds,
        annotated_bgr=vis,
    )
