"""6-Class Botanical Flower Recognition Dataset & 8-Class Pretext Dataset Generator (Milestone 3)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

IMG_SIZE = 32
FLOWER_CLASSES = [
    "Lotus_Blossom",
    "Sun_Daisy",
    "Desert_Iris",
    "Nile_Hibiscus",
    "Jasmine_Star",
    "Papyrus_Umbel",
]


def _render_flower_sample(cls_id: int, rng: np.random.Generator) -> np.ndarray:
    """Render a realistic 32x32 RGB flower specimen with spatial translation, rotation, petal geometry & clutter."""
    canvas = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    # Leafy/soil bokeh background with random spatial shift (breaks translation-fragile MLP!)
    bg_g = int(rng.integers(38, 82))
    canvas[:, :] = (int(rng.integers(20, 48)), bg_g, int(rng.integers(20, 52)))
    for _ in range(5):
        bx, by = int(rng.integers(0, IMG_SIZE)), int(rng.integers(0, IMG_SIZE))
        cv2.circle(canvas, (bx, by), int(rng.integers(2, 6)), (30, bg_g + 18, 35), -1)

    # Random flower center shift (+/- 5 px) + rotation so spatial translation invariance matters!
    cx = int(rng.integers(11, 22))
    cy = int(rng.integers(11, 22))
    rot = float(rng.uniform(0, 2 * np.pi))

    configs = [
        # (n_petals, petal_len, petal_wid, petal_bgr, core_bgr)
        (8, 8, 3, (175, 130, 240), (50, 210, 245)),   # Lotus_Blossom (pink-violet)
        (12, 9, 2, (55, 225, 250), (35, 95, 165)),    # Sun_Daisy (bright yellow, dark brown center)
        (3, 9, 4, (230, 95, 115), (75, 215, 245)),    # Desert_Iris (3 wide indigo petals)
        (5, 8, 4, (55, 55, 235), (45, 230, 250)),     # Nile_Hibiscus (5 crimson round petals)
        (5, 9, 2, (240, 245, 245), (70, 210, 230)),   # Jasmine_Star (5 slender white star petals)
        (10, 9, 1, (85, 200, 145), (60, 165, 205)),   # Papyrus_Umbel (radial green-gold rays)
    ]
    n_p, p_len, p_wid, p_col, c_col = configs[cls_id]
    jitter_col = tuple(int(np.clip(c + rng.integers(-18, 19), 0, 255)) for c in p_col)

    for k in range(n_p):
        ang = rot + (2.0 * np.pi * k / n_p)
        px = int(round(cx + 0.52 * p_len * np.cos(ang)))
        py = int(round(cy + 0.52 * p_len * np.sin(ang)))
        cv2.ellipse(canvas, (px, py), (p_len // 2 + 1, p_wid), np.degrees(ang), 0, 360, jitter_col, -1, cv2.LINE_AA)

    cv2.circle(canvas, (cx, cy), 3, c_col, -1, cv2.LINE_AA)
    noise = rng.normal(0.0, 9.0, size=canvas.shape).astype(np.float32)
    return np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def generate_pretext_and_target_datasets(
    sample_dir: Path, seed: int = 101
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[np.ndarray]]:
    """Generate large auxiliary visual-primitive pretext dataset + low-shot 6-class flower target dataset.

    Low-shot target training (24 images/class = 144 train, 180 test) highlights why Transfer Learning
    dramatically outperforms both an MLP baseline and a from-scratch CNN!
    """
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)

    # 1. Auxiliary 6-class rich pretext dataset (900 samples) to pretrain general oriented-petal/color filters
    x_pre, y_pre = [], []
    for c in range(6):
        for _ in range(150):
            bgr = _render_flower_sample(c, rng)
            # Random hue rotation for generalizable low/mid-level texture & edge filters
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            hsv[:, :, 0] = (hsv[:, :, 0].astype(np.int32) + c * 23) % 180
            aug = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            x_pre.append((aug[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1))
            y_pre.append(c)

    # 2. Target 6-class flower dataset: 26 train/class (156 total) + 35 test/class (210 total)
    x_tr, y_tr, x_te, y_te = [], [], [], []
    sample_vis: List[np.ndarray] = []
    for c in range(len(FLOWER_CLASSES)):
        for i in range(26):
            bgr = _render_flower_sample(c, rng)
            if i == 0:
                sample_vis.append(bgr)
                cv2.imwrite(str(sample_dir / f"class_{c}_{FLOWER_CLASSES[c].lower()}.png"), cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_NEAREST))
            x_tr.append((bgr[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1))
            y_tr.append(c)
        for _ in range(35):
            bgr = _render_flower_sample(c, rng)
            x_te.append((bgr[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1))
            y_te.append(c)

    return (
        np.stack(x_pre),
        np.array(y_pre, dtype=np.int64),
        np.stack(x_tr),
        np.array(y_tr, dtype=np.int64),
        np.stack(x_te),
        np.array(y_te, dtype=np.int64),
        sample_vis,
    )


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 850) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
