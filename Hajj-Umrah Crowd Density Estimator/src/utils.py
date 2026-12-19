"""Synthetic elevated-camera plaza crowd generator, Gaussian density map builder, and GIF export."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

SCENE_W = 320
SCENE_H = 224
NET_W = 160
NET_H = 112
DENS_W = 80
DENS_H = 56

SURVEILLANCE_FPS = 2.0  # 0.5 sec per monitoring frame (12.0s sequence over 24 frames)
THRESH_CAUTION = 75.0
THRESH_OVERCROWDED = 130.0
SURGE_DNDT_THRESH = 12.0  # pilgrims / second early-warning rate trigger


def render_plaza_background(rng: np.random.Generator, variant_seed: int = 0) -> np.ndarray:
    """Render elevated-camera marble walkway plaza with geometric tile seams and canopy shadows."""
    v_rng = np.random.default_rng(variant_seed)
    base_tone = int(v_rng.integers(205, 226))
    canvas = np.full((SCENE_H, SCENE_W, 3), (base_tone - 8, base_tone - 2, base_tone + 4), dtype=np.uint8)

    # Geometric marble paving grid & radial walkway lines (create non-crowd structural edges!)
    tile_step_x = int(v_rng.integers(26, 38))
    tile_step_y = int(v_rng.integers(22, 32))
    offset_x = int(v_rng.integers(0, tile_step_x))
    offset_y = int(v_rng.integers(0, tile_step_y))
    grid_col = (base_tone - 34, base_tone - 30, base_tone - 24)

    for x in range(offset_x, SCENE_W, tile_step_x):
        cv2.line(canvas, (x, 0), (x, SCENE_H), grid_col, 1)
    for y in range(offset_y, SCENE_H, tile_step_y):
        cv2.line(canvas, (0, y), (SCENE_W, y), grid_col, 1)

    # Ornamental walkway border bands (top & bottom) that produce strong high-contrast Canny edges
    n_stripes = int(v_rng.integers(2, 5))
    for i in range(n_stripes):
        by = 8 + i * 6
        cv2.line(canvas, (0, by), (SCENE_W, by), (base_tone - 65, base_tone - 55, base_tone - 42), 1)
        cv2.line(
            canvas,
            (0, SCENE_H - 1 - by),
            (SCENE_W, SCENE_H - 1 - by),
            (base_tone - 65, base_tone - 55, base_tone - 42),
            1,
        )

    # Shaded colonnade / umbrella shadow regions
    shadow = canvas.copy()
    n_pillars = int(v_rng.integers(1, 4))
    for _ in range(n_pillars):
        px = int(v_rng.integers(30, SCENE_W - 30))
        py = int(v_rng.integers(25, SCENE_H - 25))
        rx = int(v_rng.integers(22, 48))
        ry = int(v_rng.integers(14, 30))
        cv2.ellipse(shadow, (px, py), (rx, ry), 18, 0, 360, (135, 140, 148), -1)
    cv2.addWeighted(shadow, 0.34, canvas, 0.66, 0, canvas)

    noise = rng.normal(0.0, 3.0, size=canvas.shape).astype(np.float32)
    return np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def draw_pilgrims(
    canvas: np.ndarray,
    coords: np.ndarray,
    rng: np.random.Generator,
    garment_seeds: np.ndarray | None = None,
) -> np.ndarray:
    """Render elevated-view pilgrim head-and-shoulder silhouettes with slight perspective scaling."""
    img = canvas.copy()
    if len(coords) == 0:
        return img

    # Sort top-to-bottom for natural occlusion layering
    order = np.argsort(coords[:, 1])
    sorted_pts = coords[order]
    sorted_seeds = garment_seeds[order] if garment_seeds is not None else None

    garment_palette = [
        (244, 246, 248),  # White Ihram (majority)
        (236, 238, 242),
        (228, 232, 236),
        (70, 74, 82),     # Dark abaya / garment
        (175, 165, 148),  # Beige / sand robe
        (135, 110, 88),
    ]

    for idx, (x_f, y_f) in enumerate(sorted_pts):
        cx, cy = int(round(x_f)), int(round(y_f))
        # Subtle perspective scale from top (0.85) to bottom (1.18)
        scale = 0.85 + 0.33 * (y_f / SCENE_H)
        sh_rx = max(4, int(round(6.2 * scale)))
        sh_ry = max(3, int(round(4.2 * scale)))
        hd_r = max(2, int(round(2.9 * scale)))

        if sorted_seeds is not None:
            g_idx = int(sorted_seeds[idx]) % len(garment_palette)
        else:
            p = rng.random()
            g_idx = 0 if p < 0.58 else int(rng.integers(1, len(garment_palette)))
        g_col = garment_palette[g_idx]

        # Cast floor shadow
        cv2.ellipse(img, (cx + 2, cy + 3), (sh_rx, sh_ry), 0, 0, 360, (115, 118, 124), -1)
        # Shoulders
        cv2.ellipse(img, (cx, cy + 1), (sh_rx, sh_ry), 0, 0, 360, g_col, -1)
        cv2.ellipse(img, (cx, cy + 1), (sh_rx, sh_ry), 0, 0, 360, (145, 148, 155), 1)
        # Head crown
        head_col = (75, 88, 108) if g_idx != 3 else (52, 55, 62)
        cv2.circle(img, (cx, cy - 1), hd_r, head_col, -1)

    return img


def build_density_map(coords: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    """Convert full-res (SCENE_W, SCENE_H) head coordinates into (DENS_H, DENS_W) 2D Gaussian map.

    Total integral (sum of all pixels) equals exact crowd headcount len(coords).
    """
    dmap = np.zeros((DENS_H, DENS_W), dtype=np.float32)
    if len(coords) == 0:
        return dmap

    sx = DENS_W / float(SCENE_W)
    sy = DENS_H / float(SCENE_H)
    for x_f, y_f in coords:
        gx = int(np.clip(round(x_f * sx), 0, DENS_W - 1))
        gy = int(np.clip(round(y_f * sy), 0, DENS_H - 1))
        dmap[gy, gx] += 1.0

    smoothed = gaussian_filter(dmap, sigma=sigma, mode="constant")
    # Preserve exact integral = N
    s_sum = float(smoothed.sum())
    if s_sum > 1e-6:
        smoothed *= len(coords) / s_sum
    return smoothed.astype(np.float32)


def sample_crowd_points(n_people: int, rng: np.random.Generator) -> np.ndarray:
    """Sample realistic clustered + background flow pilgrim coordinates inside walkway."""
    if n_people <= 0:
        return np.zeros((0, 2), dtype=np.float32)

    n_clusters = int(rng.integers(2, 5))
    centers_x = rng.uniform(42, SCENE_W - 42, size=n_clusters)
    centers_y = rng.uniform(36, SCENE_H - 36, size=n_clusters)
    pts = []
    for i in range(n_people):
        if rng.random() < 0.72:
            c = i % n_clusters
            px = rng.normal(centers_x[c], 34.0)
            py = rng.normal(centers_y[c], 24.0)
        else:
            px = rng.uniform(16, SCENE_W - 16)
            py = rng.uniform(22, SCENE_H - 22)
        pts.append([np.clip(px, 12, SCENE_W - 12), np.clip(py, 18, SCENE_H - 18)])
    return np.array(pts, dtype=np.float32)


def generate_crowd_dataset(
    n_train: int = 120,
    n_val: int = 36,
    seed: int = 42,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, List[np.ndarray], np.ndarray, np.ndarray]:
    """Generate training & validation plaza crowd frames, network tensors, and target 2D density maps."""
    rng = np.random.default_rng(seed)

    def _make_split(n_samples: int, seed_offset: int):
        raw_bgrs: List[np.ndarray] = []
        net_xs: List[np.ndarray] = []
        dmaps: List[np.ndarray] = []
        for i in range(n_samples):
            count = int(rng.integers(18, 182))
            bg = render_plaza_background(rng, variant_seed=seed_offset + i)
            pts = sample_crowd_points(count, rng)
            img = draw_pilgrims(bg, pts, rng)
            dmap = build_density_map(pts, sigma=1.6)

            resized = cv2.resize(img, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
            rgb_chw = (resized[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)

            raw_bgrs.append(img)
            net_xs.append(rgb_chw)
            dmaps.append(dmap[None, :, :])  # (1, DENS_H, DENS_W)
        return raw_bgrs, np.stack(net_xs), np.stack(dmaps)

    tr_bgr, x_tr, y_tr = _make_split(n_train, 1000)
    va_bgr, x_va, y_va = _make_split(n_val, 5000)
    return tr_bgr, x_tr, y_tr, va_bgr, x_va, y_va


def generate_surging_video_sequence(
    n_frames: int = 24,
    seed: int = 303,
) -> Tuple[List[np.ndarray], np.ndarray, List[np.ndarray], List[int]]:
    """Synthesize a 24-frame continuous crowd inflow surge sequence along a plaza corridor."""
    rng = np.random.default_rng(seed)

    # Target crowd trajectory across 24 frames (0.0s .. 11.5s @ 2.0 FPS):
    # Steady SAFE (~48-58) -> Rapid bottleneck surge (frames 6..16) -> OVERCROWDED peak (~166)
    target_counts = [
        46, 48, 50, 52, 54, 57,          # Frames 0..5: SAFE steady flow
        63, 72, 83, 95, 107, 118,        # Frames 6..11: Surge onset (dN/dt spikes > 12 p/s!)
        127, 136, 144, 151, 157, 162,    # Frames 12..17: Crosses OVERCROWDED (130) at Frame 13
        165, 167, 166, 164, 162, 160,    # Frames 18..23: High density plateau
    ][:n_frames]

    max_pool = 210
    # Persistent pool of moving agents so crowd motion is temporally coherent in demo.gif
    pos = np.column_stack(
        [
            rng.uniform(14, SCENE_W - 14, size=max_pool),
            rng.uniform(22, SCENE_H - 22, size=max_pool),
        ]
    ).astype(np.float32)
    vel = np.column_stack(
        [
            rng.normal(3.6, 1.1, size=max_pool),
            rng.normal(0.0, 0.9, size=max_pool),
        ]
    ).astype(np.float32)
    garments = rng.choice([0, 0, 0, 1, 2, 3, 4, 5], size=max_pool)

    frames_bgr: List[np.ndarray] = []
    net_xs: List[np.ndarray] = []
    gt_dmaps: List[np.ndarray] = []

    for t in range(n_frames):
        n_active = target_counts[t]
        bg = render_plaza_background(rng, variant_seed=900)  # fixed camera plaza

        # Advance agent positions smoothly toward bottleneck center-right
        active_pos = pos[:n_active].copy()
        img = draw_pilgrims(bg, active_pos, rng, garment_seeds=garments[:n_active])
        dmap = build_density_map(active_pos, sigma=1.6)

        resized = cv2.resize(img, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
        rgb_chw = (resized[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)

        frames_bgr.append(img)
        net_xs.append(rgb_chw)
        gt_dmaps.append(dmap)

        # Update pool positions for next frame
        pos += vel + rng.normal(0.0, 0.5, size=pos.shape).astype(np.float32)
        pos[:, 0] = np.where(pos[:, 0] > SCENE_W - 12, 14.0 + (pos[:, 0] % 18.0), pos[:, 0])
        pos[:, 1] = np.clip(pos[:, 1], 20.0, SCENE_H - 20.0)

    return frames_bgr, np.stack(net_xs), gt_dmaps, target_counts


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 160) -> None:
    """Save BGR frames as a multi-frame animated GIF using Pillow."""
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
