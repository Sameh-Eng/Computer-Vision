"""Imbalanced Retinal Fundus Screening Dataset Generator (75% Normal / 25% Diabetic Retinopathy Grades 1-3)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

IMG_SIZE = 64
SEVERITY_NAMES = {
    0: "Grade 0: Normal",
    1: "Grade 1: Mild DR",
    2: "Grade 2: Moderate DR",
    3: "Grade 3: Severe DR",
}


def _render_retinal_fundus(severity: int, rng: np.random.Generator) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Synthesize a 64x64 color retinal fundus photograph with optic disc, vascular tree & grade-stratified lesions."""
    canvas = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    cx, cy = 32, 32

    # Circular fundus FOV mask + radial orange-crimson choroidal illumination
    yy, xx = np.meshgrid(np.arange(IMG_SIZE, dtype=np.float32), np.arange(IMG_SIZE, dtype=np.float32), indexing="ij")
    r_norm = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / 29.5
    fov = r_norm <= 1.0

    vignette = np.clip(1.05 - 0.38 * (r_norm ** 2), 0.0, 1.0)
    b_ch = (28.0 * vignette)
    g_ch = (78.0 + rng.uniform(-8, 8)) * vignette
    r_ch = (186.0 + rng.uniform(-12, 12)) * vignette
    fundus = np.stack([b_ch, g_ch, r_ch], axis=-1)

    # Bright optic nerve disc (nasal left or right)
    side = int(rng.choice([-1, 1]))
    od_x = cx + side * int(rng.integers(12, 16))
    od_y = cy + int(rng.integers(-3, 4))
    img = np.clip(fundus, 0, 255).astype(np.uint8)
    cv2.circle(img, (od_x, od_y), 5, (115, 210, 248), -1, cv2.LINE_AA)

    # Retinal vascular arcades radiating from optic disc
    for branch in (-1, 1):
        pts = np.array(
            [
                [od_x, od_y],
                [cx + side * 4, cy + branch * 9],
                [cx - side * 8, cy + branch * 14],
                [cx - side * 18, cy + branch * 11],
            ],
            dtype=np.int32,
        )
        cv2.polylines(img, [pts], False, (22, 42, 118), 1, cv2.LINE_AA)

    # Inject pathology lesions according to clinical severity grade (1=Mild microaneurysms, 2=Moderate exudates+hemorrhages, 3=Severe)
    lesion_center = (cx - side * 7, cy + int(rng.integers(-6, 7)))
    if severity >= 1:
        # Dark crimson microaneurysms / dot-blot hemorrhages
        n_hem = 2 if severity == 1 else (5 if severity == 2 else 9)
        for _ in range(n_hem):
            lx = int(np.clip(lesion_center[0] + rng.integers(-8, 9), 10, 54))
            ly = int(np.clip(lesion_center[1] + rng.integers(-8, 9), 10, 54))
            rad = 1 if severity == 1 else int(rng.integers(1, 4))
            cv2.circle(img, (lx, ly), rad, (14, 18, 82), -1, cv2.LINE_AA)

    if severity >= 2:
        # Bright yellow-white lipid hard exudate clusters / cotton-wool spots
        n_ex = 3 if severity == 2 else 7
        for _ in range(n_ex):
            lx = int(np.clip(lesion_center[0] + rng.integers(-7, 8), 10, 54))
            ly = int(np.clip(lesion_center[1] + rng.integers(-7, 8), 10, 54))
            rad = 1 if severity == 2 else int(rng.integers(2, 4))
            cv2.circle(img, (lx, ly), rad, (125, 232, 252), -1, cv2.LINE_AA)

    img[~fov] = 0
    noisy = img.astype(np.float32) + rng.normal(0, 3.2, img.shape).astype(np.float32)
    noisy[~fov] = 0
    return np.clip(noisy, 0, 255).astype(np.uint8), lesion_center


def generate_imbalanced_medical_dataset(
    sample_dir: Path, seed: int = 180
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, np.ndarray, Tuple[int, int]]]]:
    """Generate realistic 75% Normal / 25% Abnormal imbalanced screening splits + clinical severity grades (0..3)."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Train: 270 Normal (75%), 90 Abnormal (25%: 30 Mild, 30 Moderate, 30 Severe) -> 360 total
    train_grades = [0] * 270 + [1] * 30 + [2] * 30 + [3] * 30
    rng.shuffle(train_grades)

    # Test: 180 Normal (75%), 60 Abnormal (25%: 20 Mild, 20 Moderate, 20 Severe) -> 240 total
    test_grades = [0] * 180 + [1] * 20 + [2] * 20 + [3] * 20

    x_tr, y_tr = [], []
    for g in train_grades:
        bgr, _ = _render_retinal_fundus(g, rng)
        x_tr.append((bgr[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1))
        y_tr.append(1 if g > 0 else 0)

    x_te, y_te = [], []
    saved_grades = set()
    showcase: List[Tuple[int, np.ndarray, Tuple[int, int]]] = []
    for g in test_grades:
        bgr, lpos = _render_retinal_fundus(g, rng)
        if g not in saved_grades:
            saved_grades.add(g)
            cv2.imwrite(str(sample_dir / f"fundus_grade_{g}.png"), cv2.resize(bgr, (160, 160), interpolation=cv2.INTER_NEAREST))
            showcase.append((g, bgr, lpos))
        x_te.append((bgr[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1))
        y_te.append(1 if g > 0 else 0)

    return (
        np.stack(x_tr),
        np.array(y_tr, dtype=np.int64),
        np.stack(x_te),
        np.array(y_te, dtype=np.int64),
        np.array(test_grades, dtype=np.int64),
        showcase,
    )


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 900) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
