"""Synthetic 15-question OMR bubble-sheet generator (12 student scans with tilt, shadows & ambiguous marks)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

SHEET_W = 500
SHEET_H = 680
N_QUESTIONS = 15
OPTIONS = ["A", "B", "C", "D"]

# Canonical fiducial centers on 500x680 sheet: TL, TR, BR, BL (each 32x32 black square)
FID_CENTERS = np.float32([[38, 38], [462, 38], [462, 642], [38, 642]])
ANSWER_KEY = [1, 3, 0, 2, 1, 0, 3, 2, 1, 2, 0, 3, 1, 0, 2]  # 0=A, 1=B, 2=C, 3=D


def bubble_center(q_idx: int, opt_idx: int) -> Tuple[int, int]:
    """Return canonical (x, y) pixel center for question q_idx (0..14) and option opt_idx (0..3)."""
    y = 128 + q_idx * 33
    x = 150 + opt_idx * 72
    return x, y


@dataclass
class StudentSheetGT:
    student_id: str
    image_path: Path
    marked_choices: List[List[int]]  # list of marked option indices per question (len>1 = multi-mark, empty/faint = ambiguous)
    has_ambiguity: bool
    true_clean_score: int


def generate_cohort_sheets(sample_dir: Path, n_sheets: int = 12, seed: int = 55) -> List[StudentSheetGT]:
    """Generate 12 photographed OMR bubble sheets on desk background (including 2 ambiguous/double-mark sheets)."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)
    cohort: List[StudentSheetGT] = []

    # Question difficulty probabilities so item-analysis shows clear easy vs hard questions
    q_pass_prob = [0.92, 0.85, 0.78, 0.62, 0.88, 0.75, 0.42, 0.80, 0.70, 0.35, 0.90, 0.68, 0.82, 0.55, 0.74]

    for s_idx in range(n_sheets):
        sid = f"STU_{101 + s_idx}"
        sheet = np.full((SHEET_H, SHEET_W, 3), (246, 247, 245), dtype=np.uint8)

        # Draw 4 black corner fiducial squares (32x32)
        for fx, fy in FID_CENTERS.astype(int):
            cv2.rectangle(sheet, (fx - 16, fy - 16), (fx + 16, fy + 16), (18, 18, 20), -1)

        # Header & column labels
        cv2.putText(sheet, f"CSE381 QUIZ OMR SHEET - {sid}", (84, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 35, 45), 2, cv2.LINE_AA)
        cv2.line(sheet, (68, 74), (432, 74), (60, 65, 75), 1)
        for opt_i, ch in enumerate(OPTIONS):
            bx, _ = bubble_center(0, opt_i)
            cv2.putText(sheet, ch, (bx - 6, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 45, 55), 2, cv2.LINE_AA)

        marked_choices: List[List[int]] = []
        has_amb = s_idx in (4, 9)  # Sheet #5 has double-marks; Sheet #10 has blank + faint smudged erasure
        clean_score = 0

        for q in range(N_QUESTIONS):
            _, by = bubble_center(q, 0)
            cv2.putText(sheet, f"Q{q + 1:02d}", (74, by + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (45, 50, 60), 1, cv2.LINE_AA)

            # Determine student's mark(s)
            if s_idx == 4 and q in (3, 11):
                # Double-marked two bubbles darkly!
                c2 = (ANSWER_KEY[q] + 1) % 4
                marks = [ANSWER_KEY[q], c2]
                faint_opt = None
            elif s_idx == 9 and q == 6:
                # Left blank / half-erased smudge
                marks = []
                faint_opt = 2
            else:
                faint_opt = None
                if rng.random() < q_pass_prob[q]:
                    choice = ANSWER_KEY[q]
                else:
                    wrong = [o for o in range(4) if o != ANSWER_KEY[q]]
                    choice = int(rng.choice(wrong))
                marks = [choice]
                if choice == ANSWER_KEY[q]:
                    clean_score += 1

            marked_choices.append(marks)

            for opt_i in range(4):
                bx, by = bubble_center(q, opt_i)
                cv2.circle(sheet, (bx, by), 12, (55, 60, 68), 2, cv2.LINE_AA)
                if opt_i in marks:
                    # Realistic slightly off-center pencil/pen fill
                    ox = int(rng.integers(-2, 3))
                    oy = int(rng.integers(-2, 3))
                    shade = int(rng.integers(24, 52))
                    cv2.circle(sheet, (bx + ox, by + oy), 10, (shade, shade, shade + 6), -1, cv2.LINE_AA)
                elif faint_opt == opt_i:
                    # Ambiguous partial erasure (~38% fill intensity)
                    cv2.circle(sheet, (bx, by), 7, (145, 148, 152), -1, cv2.LINE_AA)

        # Place warped sheet onto wood/desk canvas (620x800) with perspective & shadow gradient
        desk = np.full((800, 620, 3), (95, 112, 132), dtype=np.uint8)
        src = np.float32([[0, 0], [SHEET_W, 0], [SHEET_W, SHEET_H], [0, SHEET_H]])
        jx = rng.uniform(-22, 22, size=4).astype(np.float32)
        jy = rng.uniform(-20, 20, size=4).astype(np.float32)
        base_dst = np.float32([[60, 58], [560, 62], [556, 742], [64, 738]])
        dst = base_dst + np.column_stack([jx, jy])

        H_persp = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(sheet, H_persp, (620, 800))
        mask = cv2.warpPerspective(np.full((SHEET_H, SHEET_W), 255, dtype=np.uint8), H_persp, (620, 800))
        desk[mask > 127] = warped[mask > 127]

        # Smooth uneven room illumination gradient + sensor noise
        yy, xx = np.meshgrid(np.linspace(0.84, 1.05, 800), np.linspace(0.88, 1.04, 620), indexing="ij")
        illum = (yy * xx)[:, :, None].astype(np.float32)
        lit = np.clip(desk.astype(np.float32) * illum + rng.normal(0, 2.5, desk.shape), 0, 255).astype(np.uint8)

        fpath = sample_dir / f"scan_{s_idx + 1:02d}_{sid}.png"
        cv2.imwrite(str(fpath), lit)
        cohort.append(
            StudentSheetGT(
                student_id=sid,
                image_path=fpath,
                marked_choices=marked_choices,
                has_ambiguity=has_amb,
                true_clean_score=clean_score,
            )
        )
    return cohort


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 650) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
