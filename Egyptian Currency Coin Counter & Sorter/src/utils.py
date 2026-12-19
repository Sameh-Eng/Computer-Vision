"""Utility functions and realistic synthetic dataset generator for Egyptian Coin Counter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


REFERENCE_SIZE_MM = 30.0

COIN_SPECS: Dict[str, Dict[str, float]] = {
    "25pt": {"diameter_mm": 21.0, "value_egp": 0.25},
    "50pt": {"diameter_mm": 23.5, "value_egp": 0.50},
    "1EGP": {"diameter_mm": 25.0, "value_egp": 1.00},
}


@dataclass
class GroundTruthCoin:
    """Ground-truth coin placement and physical metadata."""

    denom: str
    cx: float
    cy: float
    radius_px: float
    diameter_mm: float
    value_egp: float


@dataclass
class GroundTruthScene:
    """Ground-truth metadata for a generated overhead coin arrangement."""

    name: str
    image_path: Path
    mm_per_pixel: float
    ref_corners: np.ndarray
    coins: List[GroundTruthCoin]

    @property
    def total_egp(self) -> float:
        return round(sum(c.value_egp for c in self.coins), 2)


def _generate_surface_background(
    height: int, width: int, base_bgr: Tuple[int, int, int], rng: np.random.Generator
) -> np.ndarray:
    """Create a realistic matte studio desk background with subtle grain and lighting."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Smooth directional overhead lamp falloff
    nx = (xx - width * 0.38) / width
    ny = (yy - height * 0.32) / height
    illum = 1.035 - 0.095 * (nx * nx + ny * ny)

    bg = np.empty((height, width, 3), dtype=np.float32)
    for c in range(3):
        bg[:, :, c] = base_bgr[c] * illum

    # Subtle paper/matte surface micro-texture
    coarse_noise = rng.normal(0.0, 2.2, size=(height // 2, width // 2)).astype(np.float32)
    coarse_noise = cv2.resize(coarse_noise, (width, height), interpolation=cv2.INTER_CUBIC)
    fine_noise = rng.normal(0.0, 1.4, size=(height, width)).astype(np.float32)
    texture = cv2.GaussianBlur(coarse_noise, (5, 5), 1.1) + fine_noise
    bg += texture[:, :, None]
    return np.clip(bg, 0, 255)


def _draw_reference_square(
    canvas: np.ndarray,
    center_xy: Tuple[float, float],
    side_px: float,
    angle_deg: float,
) -> np.ndarray:
    """Render a matte-black 30.0 mm PVC calibration square with soft drop shadow."""
    rect = (center_xy, (side_px, side_px), angle_deg)
    box = cv2.boxPoints(rect).astype(np.float32)

    # Drop shadow
    shadow_layer = np.zeros(canvas.shape[:2], dtype=np.float32)
    shadow_box = (box + np.array([4.5, 5.5], dtype=np.float32)).astype(np.int32)
    cv2.fillConvexPoly(shadow_layer, shadow_box, 1.0, lineType=cv2.LINE_AA)
    shadow_layer = cv2.GaussianBlur(shadow_layer, (15, 15), 4.0)
    canvas *= 1.0 - 0.24 * shadow_layer[:, :, None]

    # High-precision anti-aliased square mask via 4x supersampling on local patch
    h, w = canvas.shape[:2]
    x0 = max(0, int(np.floor(box[:, 0].min())) - 4)
    y0 = max(0, int(np.floor(box[:, 1].min())) - 4)
    x1 = min(w, int(np.ceil(box[:, 0].max())) + 5)
    y1 = min(h, int(np.ceil(box[:, 1].max())) + 5)

    ss = 4
    ph, pw = (y1 - y0) * ss, (x1 - x0) * ss
    hi_mask = np.zeros((ph, pw), dtype=np.float32)
    local_box = ((box - np.array([x0, y0], dtype=np.float32)) * ss).astype(np.int32)
    cv2.fillConvexPoly(hi_mask, local_box, 1.0)
    alpha = cv2.resize(hi_mask, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)

    sq_color = np.array([30.0, 32.0, 34.0], dtype=np.float32)
    patch = canvas[y0:y1, x0:x1]
    canvas[y0:y1, x0:x1] = patch * (1.0 - alpha[:, :, None]) + sq_color * alpha[:, :, None]

    # Subtle internal alignment cross well inside the square so outer contour stays crisp
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    arm = int(round(side_px * 0.16))
    u8_patch = np.clip(canvas, 0, 255).astype(np.uint8)
    cv2.line(u8_patch, (cx - arm, cy), (cx + arm, cy), (72, 76, 80), 1, cv2.LINE_AA)
    cv2.line(u8_patch, (cx, cy - arm), (cx, cy + arm), (72, 76, 80), 1, cv2.LINE_AA)
    canvas[:] = u8_patch.astype(np.float32)
    return box


def _render_coin(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    r_px: float,
    denom: str,
    rot_rad: float,
) -> None:
    """Render a photorealistic Egyptian coin (25pt holed, 50pt brass, or 1EGP bimetallic)."""
    h, w = canvas.shape[:2]
    pad = int(np.ceil(r_px + 14))
    x0, x1 = max(0, int(cx) - pad), min(w, int(cx) + pad + 1)
    y0, y1 = max(0, int(cy) - pad), min(h, int(cy) + pad + 1)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    rho = np.hypot(dx, dy)
    u = rho / r_px
    theta = np.arctan2(dy, dx)

    # Soft directional drop shadow (excluding central hole for 25pt)
    sdx = xx - (cx + 4.2)
    sdy = yy - (cy + 5.0)
    su = np.hypot(sdx, sdy) / r_px
    shadow = np.clip((1.03 - su) * 9.0, 0.0, 1.0)
    if denom == "25pt":
        hole_Clear = np.clip((su - 0.22) * 14.0, 0.0, 1.0)
        shadow *= hole_Clear
    shadow = cv2.GaussianBlur(shadow.astype(np.float32), (13, 13), 3.4)
    canvas[y0:y1, x0:x1] *= 1.0 - 0.23 * shadow[:, :, None]

    # Anti-aliased coin occupancy mask
    outer_alpha = np.clip((1.0 - u) * r_px + 0.5, 0.0, 1.0)
    if denom == "25pt":
        hole_alpha = np.clip((u - 0.225) * r_px + 0.5, 0.0, 1.0)
        coin_alpha = outer_alpha * hole_alpha
    else:
        coin_alpha = outer_alpha

    # Anisotropic brushed-metal specular highlights & dome shading
    light_dir = -2.25  # top-left illumination
    spec1 = np.cos(theta - light_dir)
    spec2 = np.cos(2.0 * (theta - light_dir + 0.25 * rot_rad))
    metallic_sheen = 15.0 * spec1 + 10.5 * spec2 - 9.0 * (u * u)

    # Embossed micro-relief (stamped calligraphy/emblem texture + concentric lathe lines)
    lathe = 2.2 * np.sin(rho * 1.85)
    emblem_zone = np.exp(-((u - 0.44) ** 2) / 0.032)
    emblem = (
        6.5
        * emblem_zone
        * (
            np.sin(5.0 * (theta + rot_rad)) * np.cos(14.0 * u)
            + 0.6 * np.cos(3.0 * (theta - rot_rad) + 9.0 * u)
        )
    )

    # Outer rim bevel
    rim_mask = np.exp(-((u - 0.935) ** 2) / 0.0014)
    rim_bevel = rim_mask * (18.0 * spec1 + 5.0)
    edge_darken = -28.0 * np.exp(-((u - 0.985) ** 2) / 0.0005)

    silver_bgr = np.array([164.0, 168.0, 172.0], dtype=np.float32)
    brass_bgr = np.array([62.0, 152.0, 208.0], dtype=np.float32)

    coin_img = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)

    if denom == "1EGP":
        # Bimetallic: golden brass inner core (u < 0.635), cupronickel silver outer ring
        core_blend = np.clip((0.635 - u) * r_px * 0.9 + 0.5, 0.0, 1.0)
        coin_img = (
            brass_bgr[None, None, :] * core_blend[:, :, None]
            + silver_bgr[None, None, :] * (1.0 - core_blend[:, :, None])
        )
        seam_groove = -34.0 * np.exp(-((u - 0.635) ** 2) / 0.00045)
        relief = metallic_sheen + lathe + emblem + rim_bevel + edge_darken + seam_groove
        coin_img += relief[:, :, None]

    elif denom == "50pt":
        # Solid golden brass coin with decorative inner ring groove
        coin_img[:] = brass_bgr[None, None, :]
        inner_ring = -18.0 * np.exp(-((u - 0.78) ** 2) / 0.0005)
        center_crest = 7.5 * np.exp(-(u * u) / 0.06) * np.cos(6.0 * (theta + rot_rad))
        relief = metallic_sheen + lathe + emblem + rim_bevel + edge_darken + inner_ring + center_crest
        coin_img += relief[:, :, None]

    elif denom == "25pt":
        # Holed silver steel coin
        coin_img[:] = silver_bgr[None, None, :]
        hole_rim = np.exp(-((u - 0.255) ** 2) / 0.0008) * (-14.0 * spec1 - 6.0)
        outer_motif = 5.5 * np.exp(-((u - 0.58) ** 2) / 0.025) * np.sin(8.0 * (theta + rot_rad))
        relief = metallic_sheen + lathe + outer_motif + rim_bevel + edge_darken + hole_rim
        coin_img += relief[:, :, None]
    else:
        raise ValueError(f"Unknown denomination: {denom}")

    coin_img = np.clip(coin_img, 0.0, 255.0)
    patch = canvas[y0:y1, x0:x1]
    canvas[y0:y1, x0:x1] = (
        patch * (1.0 - coin_alpha[:, :, None]) + coin_img * coin_alpha[:, :, None]
    )


def generate_sample_coin_dataset(sample_dir: Path) -> List[GroundTruthScene]:
    """Generate 3 realistic overhead Egyptian coin photos with known ground-truth totals."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    height, width = 720, 960

    scene_configs = [
        {
            "name": "scene_01_desk_arrangement",
            "seed": 381041,
            "mm_per_pixel": 0.168,
            "bg_bgr": (228, 232, 235),
            "ref_center": (118.0, 120.0),
            "ref_angle": -3.5,
            "counts": {"1EGP": 3, "50pt": 2, "25pt": 3},  # 4.75 EGP (8 coins)
        },
        {
            "name": "scene_02_mixed_change",
            "seed": 381042,
            "mm_per_pixel": 0.182,
            "bg_bgr": (232, 229, 224),
            "ref_center": (122.0, 595.0),
            "ref_angle": 4.2,
            "counts": {"1EGP": 5, "50pt": 4, "25pt": 2},  # 7.50 EGP (11 coins)
        },
        {
            "name": "scene_03_dense_scatter",
            "seed": 381043,
            "mm_per_pixel": 0.186,
            "bg_bgr": (224, 231, 234),
            "ref_center": (835.0, 125.0),
            "ref_angle": -2.0,
            "counts": {"1EGP": 6, "50pt": 3, "25pt": 5},  # 8.75 EGP (14 coins)
        },
    ]

    scenes: List[GroundTruthScene] = []

    for cfg in scene_configs:
        rng = np.random.default_rng(cfg["seed"])
        mm_per_px = float(cfg["mm_per_pixel"])
        canvas = _generate_surface_background(height, width, cfg["bg_bgr"], rng)

        ref_side_px = REFERENCE_SIZE_MM / mm_per_px
        ref_box = _draw_reference_square(
            canvas, cfg["ref_center"], ref_side_px, cfg["ref_angle"]
        )

        # Build coin list and place without overlap
        denom_list: List[str] = []
        for denom, count in cfg["counts"].items():
            denom_list.extend([denom] * count)
        # Sort largest diameter first (after shuffling ties) for reliable dense packing
        rng.shuffle(denom_list)
        denom_list.sort(key=lambda d: COIN_SPECS[d]["diameter_mm"], reverse=True)

        placed_coins: List[GroundTruthCoin] = []
        ref_cx, ref_cy = cfg["ref_center"]
        ref_excl_r = ref_side_px * 0.76

        for denom in denom_list:
            spec = COIN_SPECS[denom]
            # Realistic tiny mint/perspective variation (+/- 0.08 mm)
            d_mm = float(spec["diameter_mm"] + rng.normal(0.0, 0.045))
            r_px = (d_mm / 2.0) / mm_per_px
            margin = r_px + 14.0

            placed = False
            for _ in range(4000):
                cx = float(rng.uniform(margin, width - margin))
                cy = float(rng.uniform(margin, height - margin))

                if np.hypot(cx - ref_cx, cy - ref_cy) < (ref_excl_r + r_px + 14.0):
                    continue

                overlap = False
                for existing in placed_coins:
                    if np.hypot(cx - existing.cx, cy - existing.cy) < (
                        r_px + existing.radius_px + 11.0
                    ):
                        overlap = True
                        break
                if not overlap:
                    rot_rad = float(rng.uniform(0.0, 2.0 * np.pi))
                    _render_coin(canvas, cx, cy, r_px, denom, rot_rad)
                    placed_coins.append(
                        GroundTruthCoin(
                            denom=denom,
                            cx=cx,
                            cy=cy,
                            radius_px=r_px,
                            diameter_mm=d_mm,
                            value_egp=float(spec["value_egp"]),
                        )
                    )
                    placed = True
                    break
            if not placed:
                raise RuntimeError(f"Could not place all coins in {cfg['name']}")

        # Mild optical sensor blur + photon noise
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.45)
        canvas += rng.normal(0.0, 1.6, size=canvas.shape).astype(np.float32)
        final_img = np.clip(canvas, 0, 255).astype(np.uint8)

        out_path = sample_dir / f"{cfg['name']}.png"
        cv2.imwrite(str(out_path), final_img)

        scenes.append(
            GroundTruthScene(
                name=cfg["name"],
                image_path=out_path,
                mm_per_pixel=mm_per_px,
                ref_corners=ref_box,
                coins=placed_coins,
            )
        )

    return scenes
