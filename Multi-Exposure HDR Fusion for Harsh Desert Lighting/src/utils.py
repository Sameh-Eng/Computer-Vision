"""Utility functions and synthetic 100,000:1 HDR desert scene generator."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Apply standard IEC 61966-2-1 sRGB opto-electronic transfer function."""
    x = np.clip(linear, 0.0, 1.0).astype(np.float32)
    srgb = np.where(
        x <= 0.0031308,
        12.92 * x,
        1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def srgb_to_linear(srgb_uint8: np.ndarray) -> np.ndarray:
    """Invert sRGB gamma curve on 8-bit image to recover linear exposure Z in [0, 1]."""
    s = srgb_uint8.astype(np.float32) / 255.0
    lin = np.where(
        s <= 0.04045,
        s / 12.92,
        np.power((s + 0.055) / 1.055, 2.4),
    )
    return np.clip(lin, 0.0, 1.0).astype(np.float32)


def _draw_hieroglyphs(canvas: np.ndarray, x0: int, y0: int, w: int, h: int) -> None:
    """Carve Egyptian-inspired geometric reliefs/hieroglyphs into a mask in [0, 1]."""
    panel = np.zeros((h, w), dtype=np.float32)
    # Cartouche border
    cv2.rectangle(panel, (8, 8), (w - 9, h - 9), 0.75, 2, cv2.LINE_AA)
    mid_x = w // 2

    # Top symbol: Solar disk with wings
    cv2.circle(panel, (mid_x, 34), 10, 1.0, -1, cv2.LINE_AA)
    cv2.ellipse(panel, (mid_x - 20, 34), (14, 5), -10, 0, 360, 0.85, -1, cv2.LINE_AA)
    cv2.ellipse(panel, (mid_x + 20, 34), (14, 5), 10, 0, 360, 0.85, -1, cv2.LINE_AA)

    # Second symbol: Ankh (key of life)
    cv2.ellipse(panel, (mid_x, 78), (9, 13), 0, 0, 360, 1.0, 3, cv2.LINE_AA)
    cv2.line(panel, (mid_x - 16, 93), (mid_x + 16, 93), 1.0, 3, cv2.LINE_AA)
    cv2.line(panel, (mid_x, 93), (mid_x, 124), 1.0, 3, cv2.LINE_AA)

    # Third symbol: Eye of Horus motif
    cv2.ellipse(panel, (mid_x, 158), (22, 9), 0, 0, 360, 0.95, 2, cv2.LINE_AA)
    cv2.circle(panel, (mid_x, 158), 5, 1.0, -1, cv2.LINE_AA)
    cv2.line(panel, (mid_x - 24, 145), (mid_x + 24, 145), 0.85, 2, cv2.LINE_AA)
    cv2.line(panel, (mid_x + 6, 167), (mid_x + 16, 184), 0.9, 2, cv2.LINE_AA)
    cv2.line(panel, (mid_x - 4, 167), (mid_x - 10, 186), 0.9, 2, cv2.LINE_AA)

    # Fourth symbol: Pyramid & water ripples
    pts = np.array([[mid_x, 204], [mid_x - 22, 234], [mid_x + 22, 234]], dtype=np.int32)
    cv2.fillPoly(panel, [pts], 0.95, cv2.LINE_AA)
    for ry in (248, 258, 268):
        for rx in range(16, w - 22, 12):
            cv2.line(panel, (rx, ry), (rx + 6, ry - 4), 0.85, 2, cv2.LINE_AA)
            cv2.line(panel, (rx + 6, ry - 4), (rx + 12, ry), 0.85, 2, cv2.LINE_AA)

    canvas[y0 : y0 + h, x0 : x0 + w] = np.maximum(canvas[y0 : y0 + h, x0 : x0 + w], panel)


def _render_scene_frame(
    height: int,
    width: int,
    walker_x: int,
    frond_angle_deg: float,
    rng: np.random.Generator,
    stone_tex: np.ndarray,
    cloud_tex: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render one linear BGR radiance frame spanning [0.001, 100.0] (100,000:1 HDR)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / float(height)
    xn = xx / float(width)

    # 1. Blazing desert sky & sun disk (radiance up to 100.0 W/sr/m^2)
    # BGR channels: warm cyan-gold desert sky
    sky_b = 10.0 + 14.0 * (1.0 - yn)
    sky_g = 13.0 + 18.0 * (1.0 - yn)
    sky_r = 16.0 + 24.0 * (1.0 - yn)
    rad = np.stack([sky_b, sky_g, sky_r], axis=-1).astype(np.float32)

    # High-altitude desert clouds (radiance 20..58, visible mainly at -2 / -1 EV)
    cloud_band = np.clip(cloud_tex * np.exp(-((yn - 0.24) / 0.16) ** 2), 0.0, 1.0)
    rad[..., 0] += cloud_band * 20.0
    rad[..., 1] += cloud_band * 26.0
    rad[..., 2] += cloud_band * 32.0

    # Blazing sun disk + solar corona centered inside the archway opening
    sun_cx, sun_cy = width * 0.44, height * 0.22
    dist_sun = np.sqrt((xx - sun_cx) ** 2 + (yy - sun_cy) ** 2)
    corona = 38.0 * np.exp(-((dist_sun / 42.0) ** 1.6))
    rad[..., 0] += corona * 0.72
    rad[..., 1] += corona * 0.90
    rad[..., 2] += corona * 1.05

    sun_disk = np.clip((21.0 - dist_sun) / 2.5, 0.0, 1.0)
    # Subtle solar limb darkening so -2 EV resolves true disk structure up to 100.0
    limb = np.clip(1.0 - 0.22 * (dist_sun / 21.0) ** 2, 0.75, 1.0)
    rad[..., 0] = np.where(sun_disk > 0, rad[..., 0] * (1 - sun_disk) + 84.0 * limb * sun_disk, rad[..., 0])
    rad[..., 1] = np.where(sun_disk > 0, rad[..., 1] * (1 - sun_disk) + 94.0 * limb * sun_disk, rad[..., 1])
    rad[..., 2] = np.where(sun_disk > 0, rad[..., 2] * (1 - sun_disk) + 100.0 * limb * sun_disk, rad[..., 2])

    # 2. Distant pyramids & desert dunes (mid-high radiance 2.0 .. 14.0)
    horizon_y = int(height * 0.52)
    # Pyramid silhouettes on horizon
    pyr_mask = np.zeros((height, width), dtype=np.uint8)
    p1 = np.array([[270, horizon_y + 8], [330, horizon_y - 62], [392, horizon_y + 8]], dtype=np.int32)
    p2 = np.array([[368, horizon_y + 8], [412, horizon_y - 40], [456, horizon_y + 8]], dtype=np.int32)
    cv2.fillPoly(pyr_mask, [p1], 255)
    cv2.fillPoly(pyr_mask, [p2], 180)
    pyr_lit = (xx < 330) | ((xx >= 368) & (xx < 412))
    for c, col_lit, col_shd in [(0, 3.2, 1.6), (1, 5.4, 2.7), (2, 8.2, 4.1)]:
        rad[..., c] = np.where(pyr_mask > 0, np.where(pyr_lit, col_lit, col_shd), rad[..., c])

    # Rolling desert dunes & sunlit courtyard floor
    dune_ridge = horizon_y + 10.0 * np.sin(xn * 9.0 + 0.5)
    ground_mask = yy >= dune_ridge
    sand_wave = 0.88 + 0.14 * np.sin(yy * 0.35 + xn * 14.0) + 0.08 * stone_tex
    grad_ground = np.clip((yy - horizon_y) / (height - horizon_y), 0.0, 1.0)
    sand_b = (2.2 + 3.0 * (1.0 - grad_ground)) * sand_wave
    sand_g = (4.4 + 5.2 * (1.0 - grad_ground)) * sand_wave
    sand_r = (7.2 + 8.0 * (1.0 - grad_ground)) * sand_wave
    rad[..., 0] = np.where(ground_mask, sand_b, rad[..., 0])
    rad[..., 1] = np.where(ground_mask, sand_g, rad[..., 1])
    rad[..., 2] = np.where(ground_mask, sand_r, rad[..., 2])

    # Sunlit stone paving slabs in foreground courtyard (y > 0.72 H)
    courtyard_y = int(height * 0.73)
    paving = yy >= courtyard_y
    tile_grid = ((xx.astype(np.int32) // 44 + yy.astype(np.int32) // 24) % 2 == 0).astype(np.float32)
    grout = ((xx.astype(np.int32) % 44 < 2) | (yy.astype(np.int32) % 24 < 2)).astype(np.float32)
    pave_scale = (0.85 + 0.15 * tile_grid) * (1.0 - 0.45 * grout) * (0.9 + 0.15 * stone_tex)
    rad[..., 0] = np.where(paving, 1.5 * pave_scale, rad[..., 0])
    rad[..., 1] = np.where(paving, 2.5 * pave_scale, rad[..., 1])
    rad[..., 2] = np.where(paving, 3.8 * pave_scale, rad[..., 2])

    # Track moving foreground objects mask
    motion_mask = np.zeros((height, width), dtype=np.uint8)

    # 3. Moving Object A: Swaying palm fronds in top-right archway view (against bright sky)
    palm_origin = (int(width * 0.67), int(height * 0.11))
    palm_canvas = np.zeros((height, width), dtype=np.uint8)
    for k in range(-3, 4):
        ang = np.deg2rad(145.0 + frond_angle_deg + k * 11.5)
        tip_x = int(palm_origin[0] + 108 * np.cos(ang))
        tip_y = int(palm_origin[1] + 88 * np.sin(ang))
        mid_pt = (
            int((palm_origin[0] + tip_x) * 0.5 + 10 * np.sin(ang)),
            int((palm_origin[1] + tip_y) * 0.5 - 12),
        )
        pts = np.array([palm_origin, mid_pt, (tip_x, tip_y)], dtype=np.int32)
        cv2.polylines(palm_canvas, [pts], False, 255, 4, cv2.LINE_AA)
    palm_bool = palm_canvas > 64
    motion_mask[palm_bool] = 255
    rad[..., 0] = np.where(palm_bool, 0.35, rad[..., 0])
    rad[..., 1] = np.where(palm_bool, 0.95, rad[..., 1])
    rad[..., 2] = np.where(palm_bool, 0.50, rad[..., 2])

    # 4. Moving Object B: Walking traveler crossing sunlit courtyard
    wy_base = int(height * 0.80)
    walker_canvas = np.zeros((height, width), dtype=np.uint8)
    # Cast shadow on sunlit stone
    cv2.ellipse(walker_canvas, (walker_x + 12, wy_base + 3), (18, 5), 10, 0, 360, 120, -1, cv2.LINE_AA)
    # Robe body + head + walking staff
    body_pts = np.array(
        [
            [walker_x - 11, wy_base],
            [walker_x - 6, wy_base - 48],
            [walker_x + 7, wy_base - 48],
            [walker_x + 12, wy_base],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(walker_canvas, [body_pts], 255, cv2.LINE_AA)
    cv2.circle(walker_canvas, (walker_x, wy_base - 57), 7, 255, -1, cv2.LINE_AA)
    cv2.line(walker_canvas, (walker_x + 13, wy_base - 62), (walker_x + 16, wy_base + 1), 220, 2, cv2.LINE_AA)

    shadow_only = (walker_canvas > 40) & (walker_canvas < 180)
    body_only = walker_canvas >= 180
    motion_mask[walker_canvas > 40] = 255

    rad[..., 0] = np.where(shadow_only, rad[..., 0] * 0.35, rad[..., 0])
    rad[..., 1] = np.where(shadow_only, rad[..., 1] * 0.35, rad[..., 1])
    rad[..., 2] = np.where(shadow_only, rad[..., 2] * 0.35, rad[..., 2])

    # Indigo/ochre desert robe in mid-low radiance (0.4 .. 1.1)
    rad[..., 0] = np.where(body_only, 0.95, rad[..., 0])
    rad[..., 1] = np.where(body_only, 0.55, rad[..., 1])
    rad[..., 2] = np.where(body_only, 0.42, rad[..., 2])

    # 5. Deeply shaded sandstone temple archway & columns (radiance 0.001 .. 0.14)
    # Outer wall covers left pillar (x < 145), right pillar (x > width - 145), and top lintel (y < 78)
    arch_mask = np.ones((height, width), dtype=np.uint8) * 255
    # Cut central arched opening
    arch_left, arch_right = 148, width - 148
    arch_spring_y = 145
    cv2.rectangle(arch_mask, (arch_left, arch_spring_y), (arch_right, height), 0, -1)
    arch_cx = (arch_left + arch_right) // 2
    arch_rx = (arch_right - arch_left) // 2
    cv2.ellipse(arch_mask, (arch_cx, arch_spring_y), (arch_rx, 76), 0, 180, 360, 0, -1)

    is_arch = arch_mask > 127
    motion_mask[is_arch] = 0  # Archway occludes anything behind it

    # Sandstone blocks & deep 0.001-radiance mortar crevices
    mortar_h = (yy.astype(np.int32) % 52) < 3
    brick_offset = ((yy.astype(np.int32) // 52) % 2) * 38
    mortar_v = ((xx.astype(np.int32) + brick_offset) % 76) < 3
    mortar = mortar_h | mortar_v

    # Warm bounce-light gradient inside shaded temple interior (0.018 .. 0.085)
    dist_opening = np.minimum(
        np.abs(xx - arch_left),
        np.abs(xx - arch_right),
    )
    rim_bounce = 0.065 * np.exp(-dist_opening / 28.0)
    base_stone = (0.022 + 0.016 * stone_tex + rim_bounce) * (1.0 - 0.85 * mortar.astype(np.float32))

    # Carve illuminated hieroglyph panels into left & right shaded columns (visible only at +1/+2 EV)
    glyphs = np.zeros((height, width), dtype=np.float32)
    _draw_hieroglyphs(glyphs, 28, 96, 92, 285)
    _draw_hieroglyphs(glyphs, width - 120, 96, 92, 285)

    # Top lintel winged sun engraving
    cv2.circle(glyphs, (arch_cx, 34), 13, 0.95, -1, cv2.LINE_AA)
    cv2.ellipse(glyphs, (arch_cx - 48, 34), (32, 8), -5, 0, 360, 0.85, -1, cv2.LINE_AA)
    cv2.ellipse(glyphs, (arch_cx + 48, 34), (32, 8), 5, 0, 360, 0.85, -1, cv2.LINE_AA)

    stone_lum = base_stone + glyphs * 0.075
    # Deepest shadow crevices clamped cleanly to 0.001 so max/min = 100.0 / 0.001 = 100,000:1
    stone_lum = np.where(mortar, 0.0012, stone_lum)

    rad[..., 0] = np.where(is_arch, np.maximum(0.001, stone_lum * 0.72), rad[..., 0])
    rad[..., 1] = np.where(is_arch, np.maximum(0.001, stone_lum * 0.94), rad[..., 1])
    rad[..., 2] = np.where(is_arch, np.maximum(0.001, stone_lum * 1.22), rad[..., 2])

    rad = np.clip(rad, 0.001, 100.0).astype(np.float32)
    return rad, motion_mask


def generate_desert_hdr_bracket(
    sample_dir: Path,
    height: int = 420,
    width: int = 640,
    seed: int = 381,
) -> Dict[str, object]:
    """Synthesize a 100,000:1 HDR desert archway scene and 5-exposure sRGB bracket."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Smooth procedural textures for sandstone grain and desert clouds
    raw_stone = rng.normal(0.5, 0.22, (height, width)).astype(np.float32)
    stone_tex = cv2.GaussianBlur(raw_stone, (5, 5), 1.1)
    stone_tex = np.clip(stone_tex, 0.0, 1.0)

    raw_cloud = rng.uniform(0.0, 1.0, (height // 8, width // 8)).astype(np.float32)
    cloud_tex = cv2.resize(raw_cloud, (width, height), interpolation=cv2.INTER_CUBIC)
    cloud_tex = cv2.GaussianBlur(cloud_tex, (31, 15), 7.0)
    cloud_tex = np.clip((cloud_tex - 0.45) * 2.4, 0.0, 1.0)

    ev_stops = [-2, -1, 0, 1, 2]
    t0 = 0.038  # 0 EV shutter time (seconds)
    shutter_times = [float(t0 * (2.0 ** ev)) for ev in ev_stops]

    # Moving object trajectory across the 5 bracketed shots (0 EV is index 2)
    walker_xs = [228, 256, 284, 312, 340]
    frond_angles = [-16.0, -8.0, 0.0, 8.0, 16.0]

    bracket_images: List[np.ndarray] = []
    bracket_paths: List[Path] = []
    motion_union = np.zeros((height, width), dtype=np.uint8)
    gt_radiance_ref: np.ndarray | None = None

    for idx, (ev, dt, wx, fang) in enumerate(zip(ev_stops, shutter_times, walker_xs, frond_angles)):
        rad_bgr, m_mask = _render_scene_frame(
            height=height,
            width=width,
            walker_x=wx,
            frond_angle_deg=fang,
            rng=rng,
            stone_tex=stone_tex,
            cloud_tex=cloud_tex,
        )
        motion_union = np.maximum(motion_union, m_mask)
        if ev == 0:
            gt_radiance_ref = rad_bgr.copy()

        # Simulate camera sensor exposure + ADC black floor + shot/read noise
        exposed = rad_bgr * dt
        shot_noise = rng.normal(0.0, 1.0, exposed.shape).astype(np.float32) * (
            0.00035 + 0.0025 * np.sqrt(np.clip(exposed, 0.0, 1.0))
        )
        # Realistic sensor ADC read floor crushes deep underexposed photons
        exposed_noisy = np.where(exposed < 0.0018, exposed * 0.25, exposed) + shot_noise
        srgb_f = linear_to_srgb(np.clip(exposed_noisy, 0.0, 1.0))
        img_u8 = np.clip(np.round(srgb_f * 255.0), 0, 255).astype(np.uint8)

        sign_str = f"{ev:+d}"
        out_path = sample_dir / f"exposure_ev_{sign_str}.png"
        cv2.imwrite(str(out_path), img_u8)

        bracket_images.append(img_u8)
        bracket_paths.append(out_path)

    assert gt_radiance_ref is not None
    dynamic_range_ratio = float(gt_radiance_ref.max() / gt_radiance_ref.min())

    return {
        "ev_stops": ev_stops,
        "shutter_times": np.array(shutter_times, dtype=np.float32),
        "images_bgr": bracket_images,
        "paths": bracket_paths,
        "gt_radiance_bgr": gt_radiance_ref,
        "motion_union_mask": motion_union,
        "scene_dynamic_range": dynamic_range_ratio,
    }


def save_animated_gif(frames_rgb: List[np.ndarray], out_path: Path, durations_ms: List[int] | int = 900) -> None:
    """Save multi-frame animated GIF via Pillow save_all=True without external codecs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(f).quantize(colors=256, method=Image.Quantize.MEDIANCUT).convert("RGB")
        for f in frames_rgb
    ]
    pil_frames[0].save(
        str(out_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=False,
    )
