"""Utilities for synthetic Cairo junction generation, homography calibration, and visualization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

CLASS_NAMES: List[str] = ["Car", "Microbus/Bus", "Truck", "Motorcycle"]
CLASS_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    0: (255, 190, 40),   # Car - cyan/sky blue
    1: (60, 210, 110),   # Microbus/Bus - emerald green
    2: (50, 140, 255),   # Truck - amber orange
    3: (220, 90, 255),   # Motorcycle - magenta
}

FRAME_W = 640
FRAME_H = 380
FPS = 15.0
COUNT_LINE_Y = 210

# Planar road polygon in image pixels (top-left, top-right, bottom-right, bottom-left)
ROAD_IMG_QUAD = np.array(
    [
        [165.0, 55.0],
        [475.0, 55.0],
        [595.0, 365.0],
        [45.0, 365.0],
    ],
    dtype=np.float32,
)

# Corresponding physical road coordinates in meters (14.0m width x 38.0m length)
ROAD_WORLD_QUAD = np.array(
    [
        [0.0, 0.0],
        [14.0, 0.0],
        [14.0, 38.0],
        [0.0, 38.0],
    ],
    dtype=np.float32,
)


@dataclass
class SimVehicle:
    """Ground-truth simulated vehicle moving in physical road coordinates (meters)."""

    veh_id: int
    cls_idx: int
    lane_x_m: float
    start_y_m: float
    speed_kmh: float
    direction: int  # +1 southbound (increasing Y_m), -1 northbound
    body_color: Tuple[int, int, int]


def get_road_homographies() -> Tuple[np.ndarray, np.ndarray]:
    """Return (H_img_to_world, H_world_to_img) 3x3 planar homography matrices."""
    h_i2w = cv2.getPerspectiveTransform(ROAD_IMG_QUAD, ROAD_WORLD_QUAD)
    h_w2i = cv2.getPerspectiveTransform(ROAD_WORLD_QUAD, ROAD_IMG_QUAD)
    return h_i2w, h_w2i


def world_to_pixel(x_m: float, y_m: float, h_w2i: np.ndarray) -> Tuple[float, float]:
    """Project physical road coordinates (meters) to image pixel (u, v)."""
    pt = np.array([[[x_m, y_m]]], dtype=np.float32)
    proj = cv2.perspectiveTransform(pt, h_w2i)[0, 0]
    return float(proj[0]), float(proj[1])


def pixel_to_world(u_px: float, v_px: float, h_i2w: np.ndarray) -> Tuple[float, float]:
    """Back-project image pixel (u, v) to planar road coordinates (meters)."""
    pt = np.array([[[u_px, v_px]]], dtype=np.float32)
    proj = cv2.perspectiveTransform(pt, h_i2w)[0, 0]
    return float(proj[0]), float(proj[1])


def render_road_background(rng: np.random.Generator | None = None) -> np.ndarray:
    """Render fixed-camera elevated Cairo multi-lane arterial junction background."""
    canvas = np.full((FRAME_H, FRAME_W, 3), (128, 152, 172), dtype=np.uint8)  # sandy urban shoulders
    _, h_w2i = get_road_homographies()

    # Sidewalk / median curbs
    outer_quad = np.array(
        [[148, 55], [492, 55], [622, 365], [18, 365]], dtype=np.int32
    )
    cv2.fillPoly(canvas, [outer_quad], (175, 180, 185))

    # Asphalt road surface
    road_poly = ROAD_IMG_QUAD.astype(np.int32)
    cv2.fillPoly(canvas, [road_poly], (62, 64, 68))

    # Cairo black-and-yellow painted curb blocks along left and right road edges
    n_blocks = 14
    for i in range(n_blocks):
        y0 = i * (38.0 / n_blocks)
        y1 = (i + 1) * (38.0 / n_blocks)
        col = (30, 195, 240) if i % 2 == 0 else (28, 28, 30)
        for side_x0, side_x1 in [(-0.55, 0.0), (14.0, 14.55)]:
            pts = np.array(
                [
                    world_to_pixel(side_x0, y0, h_w2i),
                    world_to_pixel(side_x1, y0, h_w2i),
                    world_to_pixel(side_x1, y1, h_w2i),
                    world_to_pixel(side_x0, y1, h_w2i),
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(canvas, [pts], col)

    # Central double-yellow divider at X = 7.0m
    for dx in (-0.12, 0.12):
        p0 = tuple(map(int, world_to_pixel(7.0 + dx, 0.5, h_w2i)))
        p1 = tuple(map(int, world_to_pixel(7.0 + dx, 37.5, h_w2i)))
        cv2.line(canvas, p0, p1, (45, 195, 245), 2, cv2.LINE_AA)

    # Dashed lane dividers at X = 3.5m and X = 10.5m
    for lane_div_x in (3.5, 10.5):
        for seg in range(0, 37, 4):
            p0 = tuple(map(int, world_to_pixel(lane_div_x, float(seg + 0.5), h_w2i)))
            p1 = tuple(map(int, world_to_pixel(lane_div_x, float(seg + 2.3), h_w2i)))
            cv2.line(canvas, p0, p1, (215, 218, 222), 2, cv2.LINE_AA)

    # Top header banner sky/overpass shadow
    cv2.rectangle(canvas, (0, 0), (FRAME_W, 54), (92, 106, 120), -1)
    cv2.line(canvas, (0, 54), (FRAME_W, 54), (50, 55, 62), 2)

    if rng is not None:
        noise = rng.normal(0.0, 2.2, size=canvas.shape).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return canvas


def draw_vehicle_sprite(
    canvas: np.ndarray,
    cls_idx: int,
    cx: int,
    cy: int,
    scale: float,
    body_color: Tuple[int, int, int],
    direction: int = 1,
) -> Tuple[int, int, int, int]:
    """Draw distinct geometric/textured vehicle appearance onto canvas and return bbox (x1, y1, x2, y2)."""
    if cls_idx == 0:  # Car (sedan)
        w = max(18, int(round(30 * scale)))
        h = max(24, int(round(42 * scale)))
        x1, y1 = cx - w // 2, cy - h // 2
        x2, y2 = x1 + w, y1 + h
        # Drop shadow
        cv2.rectangle(canvas, (x1 + 2, y1 + 3), (x2 + 2, y2 + 3), (32, 32, 35), -1)
        # Main body
        cv2.rectangle(canvas, (x1, y1), (x2, y2), body_color, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (25, 25, 30), 1)
        # Windshield + cabin roof + rear window
        pad_x = max(2, w // 6)
        cv2.rectangle(canvas, (x1 + pad_x, y1 + h // 5), (x2 - pad_x, y2 - h // 5), (55, 65, 78), -1)
        roof_col = tuple(min(255, int(c * 1.12)) for c in body_color)
        cv2.rectangle(canvas, (x1 + pad_x + 1, y1 + int(h * 0.36)), (x2 - pad_x - 1, y2 - int(h * 0.32)), roof_col, -1)
        # Headlights / taillights
        ly = y2 - 3 if direction > 0 else y1 + 2
        cv2.circle(canvas, (x1 + 4, ly), max(1, int(2 * scale)), (210, 245, 255), -1)
        cv2.circle(canvas, (x2 - 4, ly), max(1, int(2 * scale)), (210, 245, 255), -1)

    elif cls_idx == 1:  # Cairo Microbus / Bus (white/teal stripe + multiple side windows + roof rack)
        w = max(24, int(round(38 * scale)))
        h = max(40, int(round(68 * scale)))
        x1, y1 = cx - w // 2, cy - h // 2
        x2, y2 = x1 + w, y1 + h
        cv2.rectangle(canvas, (x1 + 3, y1 + 3), (x2 + 3, y2 + 3), (30, 30, 34), -1)
        # Classic white body with horizontal Cairo microbus teal/blue band
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (236, 240, 242), -1)
        cv2.rectangle(canvas, (x1, y1 + h // 3), (x2, y1 + (2 * h) // 3), body_color, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 45, 50), 1)
        # 4 dark passenger window bands
        for wi in range(4):
            wy1 = y1 + 5 + wi * max(6, (h - 12) // 4)
            wy2 = min(y2 - 4, wy1 + max(4, (h - 22) // 5))
            cv2.rectangle(canvas, (x1 + 3, wy1), (x2 - 3, wy2), (48, 56, 68), -1)
        # Roof AC unit
        cv2.rectangle(canvas, (cx - w // 4, cy - h // 8), (cx + w // 4, cy + h // 8), (195, 200, 205), -1)

    elif cls_idx == 2:  # Heavy Truck (colored cab + ribbed gray/beige cargo box trailer)
        w = max(28, int(round(44 * scale)))
        h = max(48, int(round(82 * scale)))
        x1, y1 = cx - w // 2, cy - h // 2
        x2, y2 = x1 + w, y1 + h
        cv2.rectangle(canvas, (x1 + 3, y1 + 4), (x2 + 3, y2 + 4), (28, 28, 32), -1)
        cab_h = max(12, int(h * 0.26))
        if direction > 0:
            # Cargo trailer on top, cab at bottom (facing south)
            cv2.rectangle(canvas, (x1, y1), (x2, y2 - cab_h), (168, 172, 178), -1)
            cv2.rectangle(canvas, (x1 + 2, y2 - cab_h), (x2 - 2, y2), body_color, -1)
            cv2.rectangle(canvas, (x1 + 4, y2 - cab_h // 2), (x2 - 4, y2 - 3), (45, 55, 65), -1)
            rib_start, rib_end = y1 + 5, y2 - cab_h - 3
        else:
            # Cab on top (facing north), cargo trailer below
            cv2.rectangle(canvas, (x1 + 2, y1), (x2 - 2, y1 + cab_h), body_color, -1)
            cv2.rectangle(canvas, (x1 + 4, y1 + 3), (x2 - 4, y1 + cab_h // 2), (45, 55, 65), -1)
            cv2.rectangle(canvas, (x1, y1 + cab_h), (x2, y2), (168, 172, 178), -1)
            rib_start, rib_end = y1 + cab_h + 5, y2 - 3
        for ry in range(rib_start, rib_end, max(5, int(9 * scale))):
            cv2.line(canvas, (x1 + 2, ry), (x2 - 2, ry), (120, 124, 130), 1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (35, 38, 42), 2)

    else:  # Motorcycle (narrow two-wheeler + rider silhouette + bright helmet)
        w = max(10, int(round(15 * scale)))
        h = max(18, int(round(29 * scale)))
        x1, y1 = cx - w // 2, cy - h // 2
        x2, y2 = x1 + w, y1 + h
        # Front & rear tires
        cv2.line(canvas, (cx, y1 + 1), (cx, y2 - 1), (22, 22, 26), max(3, int(5 * scale)))
        # Bike frame
        cv2.rectangle(canvas, (x1 + 2, y1 + h // 4), (x2 - 2, y2 - h // 4), body_color, -1)
        # Handlebars
        hbar_y = y2 - h // 3 if direction > 0 else y1 + h // 3
        cv2.line(canvas, (x1, hbar_y), (x2, hbar_y), (190, 195, 200), max(1, int(2 * scale)))
        # Rider shoulders & bright helmet
        cv2.ellipse(canvas, (cx, cy), (max(3, w // 2 - 1), max(4, h // 5)), 0, 0, 360, (45, 50, 65), -1)
        cv2.circle(canvas, (cx, cy), max(3, int(4.5 * scale)), (40, 220, 250), -1)

    return max(0, x1), max(0, y1), min(FRAME_W - 1, x2), min(FRAME_H - 1, y2)


def extract_square_crop_tensor(
    bgr_img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    crop_size: int = 48,
) -> np.ndarray:
    """Extract an aspect-ratio-preserving square crop around bbox and return (3, H, W) RGB float32."""
    h_img, w_img = bgr_img.shape[:2]
    bw = max(4, x2 - x1)
    bh = max(4, y2 - y1)
    side = int(round(max(bw, bh) * 1.18)) + 4
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    half = side // 2
    sx1, sy1 = cx - half, cy - half
    sx2, sy2 = sx1 + side, sy1 + side

    # Pad with road-asphalt neutral gray if square extends past image border
    pad_l = max(0, -sx1)
    pad_t = max(0, -sy1)
    pad_r = max(0, sx2 - w_img)
    pad_b = max(0, sy2 - h_img)
    crop = bgr_img[max(0, sy1) : min(h_img, sy2), max(0, sx1) : min(w_img, sx2)]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(
            crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(62, 64, 68)
        )
    resized = cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
    rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
    return rgb.transpose(2, 0, 1)


def generate_crop_dataset(
    n_per_class_train: int = 120,
    n_per_class_val: int = 35,
    crop_size: int = 48,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize labeled 4-class vehicle crops (N, 3, H, W) float32 in [0, 1]."""
    rng = np.random.default_rng(seed)
    palettes = {
        0: [(195, 55, 50), (60, 75, 195), (210, 215, 220), (55, 155, 185), (48, 52, 60)],
        1: [(165, 150, 35), (45, 155, 65), (195, 110, 35), (50, 130, 190)],
        2: [(35, 95, 205), (45, 165, 215), (40, 60, 165), (70, 135, 65)],
        3: [(45, 45, 210), (195, 70, 45), (50, 180, 90), (160, 60, 180)],
    }

    def _build_split(n_per_cls: int) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for cls_idx in range(4):
            for _ in range(n_per_cls):
                patch_sz = 128
                asphalt_val = int(rng.integers(54, 74))
                patch = np.full((patch_sz, patch_sz, 3), asphalt_val, dtype=np.uint8)
                if rng.random() < 0.45:
                    lx = int(rng.integers(14, patch_sz - 14))
                    col = (205, 210, 215) if rng.random() < 0.7 else (45, 195, 245)
                    cv2.line(patch, (lx, 0), (lx, patch_sz - 1), col, 2)
                scale = float(rng.uniform(0.62, 1.22))
                direction = 1 if rng.random() < 0.5 else -1
                color = palettes[cls_idx][int(rng.integers(0, len(palettes[cls_idx])))]
                jx = int(rng.integers(-4, 5))
                jy = int(rng.integers(-4, 5))
                x1, y1, x2, y2 = draw_vehicle_sprite(
                    patch, cls_idx, patch_sz // 2 + jx, patch_sz // 2 + jy, scale, color, direction
                )
                noise = rng.normal(0.0, 3.0, size=patch.shape).astype(np.float32)
                patch_noisy = np.clip(patch.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                # Simulate slight bbox jitter from MOG2 contour
                bx1 = max(0, x1 + int(rng.integers(-3, 3)))
                by1 = max(0, y1 + int(rng.integers(-3, 3)))
                bx2 = min(patch_sz - 1, x2 + int(rng.integers(-2, 4)))
                by2 = min(patch_sz - 1, y2 + int(rng.integers(-2, 4)))
                crop_chw = extract_square_crop_tensor(patch_noisy, bx1, by1, bx2, by2, crop_size)
                xs.append(crop_chw)
                ys.append(cls_idx)
        idx = rng.permutation(len(xs))
        return np.stack(xs)[idx], np.array(ys, dtype=np.int64)[idx]

    x_train, y_train = _build_split(n_per_class_train)
    x_val, y_val = _build_split(n_per_class_val)
    return x_train, y_train, x_val, y_val


def generate_junction_sequence(
    n_frames: int = 28,
    n_warmup: int = 10,
    seed: int = 101,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[SimVehicle], Dict[int, int]]:
    """Generate warmup empty frames + 28-frame multi-lane Cairo traffic sequence with exact GT."""
    rng = np.random.default_rng(seed)
    _, h_w2i = get_road_homographies()

    warmup_frames = [render_road_background(rng) for _ in range(n_warmup)]

    # Counting line Y=210 px corresponds to world Y_m ~ 22.9m.
    # Design 8 well-spaced vehicles across 4 lanes (lanes centered at X_m = 1.8, 5.2, 8.8, 12.2m)
    # so every vehicle crosses Y_m ~ 22.9m cleanly within the 28 frames (1.87 seconds at 15 FPS)
    # without bounding-box collisions.
    vehicles = [
        # Lane 1 (X=1.8m, Southbound +1): Car early, Motorcycle late
        SimVehicle(1, 0, 1.85, 16.0, 48.0, +1, (195, 65, 50)),
        SimVehicle(2, 3, 1.75, 2.0,  58.0, +1, (45, 55, 210)),
        # Lane 2 (X=5.2m, Southbound +1): Microbus early, Car late
        SimVehicle(3, 1, 5.20, 16.5, 44.0, +1, (165, 150, 35)),
        SimVehicle(4, 0, 5.25, 1.5,  58.0, +1, (60, 80, 195)),
        # Lane 3 (X=8.8m, Northbound -1): Truck early, Car late
        SimVehicle(5, 2, 8.80, 32.5, 44.0, -1, (38, 100, 210)),
        SimVehicle(6, 0, 8.75, 47.0, 54.0, -1, (55, 160, 190)),
        # Lane 4 (X=12.2m, Northbound -1): Microbus early, Truck late
        SimVehicle(7, 1, 12.20, 33.0, 46.0, -1, (45, 155, 65)),
        SimVehicle(8, 2, 12.15, 47.5, 52.0, -1, (45, 160, 215)),
    ]

    frames: List[np.ndarray] = []
    for t in range(n_frames):
        frame = render_road_background(rng)
        dt_sec = t / FPS
        # Sort by y_m ascending so closer vehicles (larger y_m) render on top
        active_draw = []
        for v in vehicles:
            v_mps = v.speed_kmh / 3.6
            curr_y_m = v.start_y_m + v.direction * v_mps * dt_sec
            if -2.5 <= curr_y_m <= 39.5:
                active_draw.append((curr_y_m, v))
        active_draw.sort(key=lambda item: item[0])

        for curr_y_m, v in active_draw:
            u_px, v_px = world_to_pixel(v.lane_x_m, curr_y_m, h_w2i)
            # Perspective scale increases smoothly from top of road (0.62) to bottom (1.18)
            persp_scale = float(np.clip(0.58 + 0.62 * (curr_y_m / 38.0), 0.55, 1.25))
            draw_vehicle_sprite(
                frame,
                v.cls_idx,
                int(round(u_px)),
                int(round(v_px)),
                persp_scale,
                v.body_color,
                v.direction,
            )
        frames.append(frame)

    # Compute exact GT line crossings over the 28 frames
    gt_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for v in vehicles:
        v_mps = v.speed_kmh / 3.6
        ys_px = []
        for t in range(n_frames):
            ym = v.start_y_m + v.direction * v_mps * (t / FPS)
            if -2.5 <= ym <= 39.5:
                _, vp = world_to_pixel(v.lane_x_m, ym, h_w2i)
                ys_px.append(vp)
        for i in range(1, len(ys_px)):
            if (ys_px[i - 1] < COUNT_LINE_Y <= ys_px[i]) or (ys_px[i - 1] > COUNT_LINE_Y >= ys_px[i]):
                gt_counts[v.cls_idx] += 1
                break

    return warmup_frames, frames, vehicles, gt_counts


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 110) -> None:
    """Save a list of BGR numpy images as a multi-frame animated GIF via Pillow."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
