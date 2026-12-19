"""Motion sequence & ground-truth segmentation benchmark dataset generator (Milestone 4: Labs 12-13)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image


def generate_motion_sequence(
    sample_dir: Path, n_frames: int = 22, n_warmup: int = 8, seed: int = 14
) -> Tuple[List[np.ndarray], List[np.ndarray], int]:
    """Generate a textured 2-lane avenue sequence with 4 moving vehicles for LK flow & MOG2 counting."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)
    W, H = 560, 320

    bg = np.full((H, W, 3), (152, 160, 168), dtype=np.uint8)
    # Sidewalks, trees, road asphalt & dashed center divider
    bg[75:255, :] = (76, 80, 86)
    cv2.line(bg, (0, 75), (W, 75), (220, 224, 228), 3)
    cv2.line(bg, (0, 255), (W, 255), (220, 224, 228), 3)
    for x in range(15, W, 55):
        cv2.line(bg, (x, 165), (x + 28, 165), (230, 215, 95), 2)
    for tx in range(45, W, 110):
        cv2.circle(bg, (tx, 38), 18, (64, 132, 72), -1)
        cv2.circle(bg, (tx + 25, 288), 16, (58, 125, 68), -1)

    # Moving vehicles: (x0, y_lane, vx, w, h, bgr)
    vehicles = [
        (-45.0, 102, 14.5, 66, 34, (45, 75, 225)),
        (110.0, 192, 11.5, 82, 38, (225, 165, 45)),
        (585.0, 108, -13.5, 62, 32, (65, 190, 95)),
        (-160.0, 196, 16.0, 70, 34, (195, 80, 185)),
    ]
    tripwire_x = W // 2  # x = 280

    warmup = [
        np.clip(bg.astype(np.float32) + rng.normal(0, 2.2, bg.shape), 0, 255).astype(np.uint8)
        for _ in range(n_warmup)
    ]

    frames: List[np.ndarray] = []
    gt_crossings = 0
    for t in range(n_frames):
        canvas = bg.copy()
        for x0, cy, vx, vw, vh, col in vehicles:
            cx_prev = x0 + (t - 1) * vx
            cx_now = x0 + t * vx
            if t > 0 and ((cx_prev < tripwire_x <= cx_now) or (cx_prev > tripwire_x >= cx_now)):
                gt_crossings += 1
            x_l = int(round(cx_now - vw / 2))
            y_t = int(round(cy - vh / 2))
            if x_l + vw > 0 and x_l < W:
                cv2.rectangle(canvas, (x_l, y_t), (x_l + vw, y_t + vh), col, -1)
                # Internal windshield/roof high-corner detail for Lucas-Kanade keypoints!
                cv2.rectangle(canvas, (x_l + 12, y_t + 5), (x_l + vw - 12, y_t + vh - 5), (42, 48, 56), -1)
                cv2.line(canvas, (x_l + 12, y_t + 5), (x_l + vw - 12, y_t + vh - 5), (215, 220, 225), 1)
                cv2.circle(canvas, (x_l + 8, y_t + 8), 3, (245, 245, 210), -1)
                cv2.circle(canvas, (x_l + vw - 8, y_t + vh - 8), 3, (245, 245, 210), -1)

        noisy = np.clip(canvas.astype(np.float32) + rng.normal(0, 2.2, canvas.shape), 0, 255).astype(np.uint8)
        frames.append(noisy)

    cv2.imwrite(str(sample_dir / "motion_frame_06.png"), frames[6])
    cv2.imwrite(str(sample_dir / "motion_frame_14.png"), frames[14])
    return warmup, frames, gt_crossings


def generate_segmentation_benchmark(
    sample_dir: Path, seed: int = 88
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Generate 5 multi-object foreground scenes with textured illumination & exact binary GT masks."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)
    W, H = 320, 240
    dataset: List[Tuple[str, np.ndarray, np.ndarray]] = []

    configs = [
        ("seg_01_ceramic_vase", [(160, 125, 48, 68, (45, 85, 210)), (160, 62, 26, 18, (55, 100, 225))]),
        ("seg_02_dual_gears", [(108, 120, 42, 42, (205, 145, 42)), (215, 122, 38, 38, (50, 175, 95))]),
        ("seg_03_citrus_cluster", [(135, 130, 44, 38, (32, 135, 235)), (198, 112, 36, 34, (40, 190, 245))]),
        ("seg_04_mechanical_part", [(160, 120, 72, 34, (190, 65, 145)), (160, 120, 26, 66, (185, 70, 150))]),
        ("seg_05_specimen_pair", [(112, 108, 36, 52, (60, 165, 210)), (212, 134, 42, 34, (55, 95, 220))]),
    ]

    for idx, (name, shapes) in enumerate(configs):
        # Uneven shaded background so naive global Otsu struggles slightly vs GrabCut/Watershed!
        yy, xx = np.meshgrid(np.linspace(0.65, 1.15, H), np.linspace(0.72, 1.12, W), indexing="ij")
        bg_base = (155.0 * yy * xx).astype(np.float32)
        bg = np.stack([bg_base * 1.04, bg_base * 1.00, bg_base * 0.94], axis=-1)
        # Subtle background checkerboard clutter near borders
        for gx in range(0, W, 32):
            bg[:, gx : gx + 2, :] *= 0.86

        canvas = np.clip(bg, 0, 255).astype(np.uint8)
        gt_mask = np.zeros((H, W), dtype=np.uint8)

        for cx, cy, rx, ry, col in shapes:
            cv2.ellipse(gt_mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
            # Object shading + internal highlight so object has realistic 3D intensity range
            obj_layer = np.zeros_like(canvas)
            cv2.ellipse(obj_layer, (cx, cy), (rx, ry), 0, 0, 360, col, -1)
            cv2.ellipse(obj_layer, (cx - rx // 4, cy - ry // 4), (rx // 2, ry // 2), 0, 0, 360,
                        tuple(min(255, c + 36) for c in col), -1)
            sel = gt_mask > 0
            # Blend onto canvas for newly added shape pixels
            shape_m = np.zeros((H, W), dtype=np.uint8)
            cv2.ellipse(shape_m, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
            canvas[shape_m > 0] = obj_layer[shape_m > 0]

        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.6)
        canvas = np.clip(canvas.astype(np.float32) + rng.normal(0, 4.0, canvas.shape), 0, 255).astype(np.uint8)
        if idx < 3:
            cv2.imwrite(str(sample_dir / f"{name}.png"), canvas)
        dataset.append((name, canvas, (gt_mask > 127).astype(np.uint8)))

    return dataset


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 180) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
