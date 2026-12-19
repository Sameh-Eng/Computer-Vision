"""Synthetic Cairo Ring-Road day/night dashcam sequence generator & GIF export (Catalog #2)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

FRAME_W = 640
FRAME_H = 360
HORIZON_Y = 148
LANE_WIDTH_METERS = 3.65


def generate_dashcam_sequences(
    sample_dir: Path, n_frames: int = 24, seed: int = 12
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
    """Synthesize 24-frame Day & Night Cairo Ring-Road clips with lateral vehicle drift and a leading car."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Sinusoidal lateral ego-vehicle drift in meters (crosses +/-0.42m departure threshold mid-clip)
    t_arr = np.linspace(0.0, 2.0 * np.pi, n_frames)
    gt_offsets_m = 0.58 * np.sin(t_arr)  # positive = drifted right of lane center

    day_frames: List[np.ndarray] = []
    night_frames: List[np.ndarray] = []

    for idx in range(n_frames):
        drift_px = int(round(gt_offsets_m[idx] * 92.0))  # ~92 px per meter at bumper bottom

        for mode in ("day", "night"):
            canvas = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
            if mode == "day":
                # Bright dusty Cairo sky + desert barriers
                for y in range(HORIZON_Y):
                    k = y / float(HORIZON_Y)
                    canvas[y, :] = (int(235 - 30 * k), int(205 - 15 * k), int(165 + 35 * k))
                canvas[HORIZON_Y:, :] = (88, 92, 96)
            else:
                # Night Ring-Road sky + dark asphalt + streetlamp pools
                canvas[:HORIZON_Y, :] = (28, 22, 18)
                canvas[HORIZON_Y:, :] = (34, 35, 38)
                # Overhead sodium-vapor streetlamps
                for lx in (140, 320, 500):
                    cv2.circle(canvas, (lx, 58), 9, (110, 210, 255), -1)
                    cv2.circle(canvas, (lx, 58), 26, (45, 95, 140), 2)

            # Concrete New-Jersey median barrier & skyline silhouettes
            cv2.rectangle(canvas, (0, HORIZON_Y - 12), (FRAME_W, HORIZON_Y + 4), (115, 118, 122) if mode == "day" else (52, 54, 58), -1)

            vp_x = FRAME_W // 2 - int(round(drift_px * 0.18))
            left_bot_x = 128 - drift_px
            right_bot_x = 512 - drift_px

            # Solid left yellow/white shoulder & dashed right lane markings
            line_col = (232, 236, 240) if mode == "day" else (188, 198, 208)
            cv2.line(canvas, (vp_x - 26, HORIZON_Y + 14), (left_bot_x, FRAME_H - 1), line_col, 5, cv2.LINE_AA)

            # Moving dashed right lane segments (animated phase)
            n_dashes = 6
            phase = (idx * 0.22) % 1.0
            for d in range(n_dashes):
                s0 = ((d + phase) / n_dashes) ** 1.45
                s1 = min(1.0, ((d + phase + 0.55) / n_dashes) ** 1.45)
                if s1 <= s0:
                    continue
                y0 = int(round((HORIZON_Y + 14) + s0 * (FRAME_H - 15 - HORIZON_Y)))
                y1 = int(round((HORIZON_Y + 14) + s1 * (FRAME_H - 15 - HORIZON_Y)))
                x0 = int(round((vp_x + 26) + s0 * (right_bot_x - (vp_x + 26))))
                x1 = int(round((vp_x + 26) + s1 * (right_bot_x - (vp_x + 26))))
                thickness = max(2, int(round(2 + 4 * s1)))
                cv2.line(canvas, (x0, y0), (x1, y1), line_col, thickness, cv2.LINE_AA)

            # Adjacent outer lane markings (clutter test)
            cv2.line(canvas, (vp_x + 68, HORIZON_Y + 18), (right_bot_x + 230, FRAME_H - 1), (165, 168, 172) if mode == "day" else (95, 98, 105), 3)

            # Leading vehicle ahead in lane (subtle vertical oscillation / distance change)
            car_cx = vp_x + int(round((0.5 * (left_bot_x + right_bot_x) - vp_x) * 0.42))
            car_y1 = 232 + int(round(6 * np.cos(t_arr[idx])))
            car_w, car_h = 68, 48
            x_l, y_t = car_cx - car_w // 2, car_y1 - car_h
            body_col = (180, 72, 52) if mode == "day" else (85, 45, 38)
            cv2.rectangle(canvas, (x_l, y_t + 12), (x_l + car_w, car_y1), body_col, -1)
            cv2.rectangle(canvas, (x_l + 9, y_t), (x_l + car_w - 9, y_t + 16), (60, 70, 80), -1)
            # Taillights & bumper edges
            tail_col = (40, 45, 225) if mode == "day" else (55, 70, 255)
            cv2.rectangle(canvas, (x_l + 4, y_t + 20), (x_l + 15, y_t + 30), tail_col, -1)
            cv2.rectangle(canvas, (x_l + car_w - 15, y_t + 20), (x_l + car_w - 4, y_t + 30), tail_col, -1)
            cv2.rectangle(canvas, (x_l + 24, y_t + 24), (x_l + 44, y_t + 33), (230, 230, 235), -1)

            if mode == "night":
                # Ego headlight cone & asphalt glare
                cone = np.zeros_like(canvas)
                pts = np.array([[vp_x - 30, HORIZON_Y + 35], [vp_x + 30, HORIZON_Y + 35], [560, FRAME_H], [80, FRAME_H]])
                cv2.fillPoly(cone, [pts], (46, 52, 58))
                canvas = cv2.add(canvas, cone)

            noise_sigma = 4.0 if mode == "day" else 7.5
            noisy = canvas.astype(np.float32) + rng.normal(0.0, noise_sigma, size=canvas.shape).astype(np.float32)
            frame_out = np.clip(noisy, 0, 255).astype(np.uint8)

            if mode == "day":
                day_frames.append(frame_out)
            else:
                night_frames.append(frame_out)

    cv2.imwrite(str(sample_dir / "ring_road_day_00.png"), day_frames[0])
    cv2.imwrite(str(sample_dir / "ring_road_day_06_drift.png"), day_frames[6])
    cv2.imwrite(str(sample_dir / "ring_road_night_00.png"), night_frames[0])
    cv2.imwrite(str(sample_dir / "ring_road_night_18_drift.png"), night_frames[18])
    return day_frames, night_frames, gt_offsets_m


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 160) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
