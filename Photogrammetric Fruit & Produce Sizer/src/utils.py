"""Calibrated inspection-tray produce generator (Egyptian tomatoes & dates next to a 50mm reference card)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

REF_CARD_MM = 50.0
WORKPLANE_W = 680
WORKPLANE_H = 460
PX_PER_MM_CANON = 2.80  # 1 mm = 2.80 px on rectified plane -> 50mm card is 140x140 px


@dataclass
class ProduceItemGT:
    kind: str         # 'Tomato' | 'Date'
    major_mm: float
    minor_mm: float
    ripeness: str     # 'Grade A Ripe' | 'Grade B Turning' | 'Unripe'
    center_mm: Tuple[float, float]
    angle_deg: float


@dataclass
class ProduceTrayGT:
    name: str
    image_path: Path
    warped_bgr: np.ndarray
    gt_mask_rectified: np.ndarray
    items: List[ProduceItemGT]


def generate_produce_trays(sample_dir: Path, seed: int = 81) -> List[ProduceTrayGT]:
    """Synthesize 3 mildly-angled calibrated inspection trays with 50x50mm fiducial card + produce specimens."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)

    color_map = {
        ("Tomato", "Grade A Ripe"): (36, 48, 215),      # Deep crimson red (BGR)
        ("Tomato", "Grade B Turning"): (38, 138, 232),  # Amber-orange turning
        ("Tomato", "Unripe"): (58, 165, 92),            # Chlorophyll green
        ("Date", "Grade A Ripe"): (38, 52, 135),        # Rich mahogany-crimson Zaghloul/Medjool
        ("Date", "Grade B Turning"): (42, 165, 228),    # Golden-yellow Barhi turning
    }

    trays_spec = [
        (
            "tray_01_tomato_grading",
            [
                ProduceItemGT("Tomato", 62.0, 58.0, "Grade A Ripe", (115.0, 62.0), 12.0),
                ProduceItemGT("Tomato", 54.0, 51.0, "Grade B Turning", (190.0, 66.0), -18.0),
                ProduceItemGT("Tomato", 47.0, 44.0, "Unripe", (152.0, 125.0), 8.0),
            ],
        ),
        (
            "tray_02_egyptian_dates",
            [
                ProduceItemGT("Date", 46.0, 23.0, "Grade A Ripe", (110.0, 55.0), 25.0),
                ProduceItemGT("Date", 42.0, 21.5, "Grade A Ripe", (175.0, 58.0), -14.0),
                ProduceItemGT("Date", 38.0, 20.0, "Grade B Turning", (122.0, 118.0), 5.0),
                ProduceItemGT("Date", 44.0, 22.0, "Grade B Turning", (190.0, 120.0), 32.0),
            ],
        ),
        (
            "tray_03_mixed_harvest",
            [
                ProduceItemGT("Tomato", 59.0, 55.5, "Grade A Ripe", (116.0, 65.0), -6.0),
                ProduceItemGT("Date", 45.0, 22.5, "Grade A Ripe", (192.0, 56.0), 20.0),
                ProduceItemGT("Tomato", 49.5, 46.5, "Unripe", (185.0, 122.0), 15.0),
                ProduceItemGT("Date", 39.5, 20.5, "Grade B Turning", (112.0, 128.0), -22.0),
            ],
        ),
    ]

    trays_out: List[ProduceTrayGT] = []
    card_px = int(round(REF_CARD_MM * PX_PER_MM_CANON))  # 140 px

    for idx, (tname, items) in enumerate(trays_spec):
        # Neutral light-gray inspection mat (680x460 canonical plane)
        plane = np.full((WORKPLANE_H, WORKPLANE_W, 3), (232, 234, 236), dtype=np.uint8)
        gt_mask = np.zeros((WORKPLANE_H, WORKPLANE_W), dtype=np.uint8)

        # Draw 50x50 mm matte black calibration square at top-left (40, 40) -> (180, 180) with white inner cross
        c_x0, c_y0 = 38, 42
        cv2.rectangle(plane, (c_x0, c_y0), (c_x0 + card_px, c_y0 + card_px), (22, 24, 26), -1)
        cv2.putText(plane, "50x50mm", (c_x0 + 24, c_y0 + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 2, cv2.LINE_AA)

        for item in items:
            cx = int(round(item.center_mm[0] * PX_PER_MM_CANON))
            cy = int(round(item.center_mm[1] * PX_PER_MM_CANON))
            ax_maj = int(round(0.5 * item.major_mm * PX_PER_MM_CANON))
            ax_min = int(round(0.5 * item.minor_mm * PX_PER_MM_CANON))
            base_bgr = color_map[(item.kind, item.ripeness)]

            # Soft contact shadow slightly offset
            shadow = plane.copy()
            cv2.ellipse(shadow, (cx + 4, cy + 5), (ax_maj, ax_min), item.angle_deg, 0, 360, (175, 178, 182), -1)
            cv2.addWeighted(shadow, 0.35, plane, 0.65, 0, plane)

            # Produce body + specular glossy highlight
            cv2.ellipse(plane, (cx, cy), (ax_maj, ax_min), item.angle_deg, 0, 360, base_bgr, -1, cv2.LINE_AA)
            hi_bgr = tuple(min(255, c + 42) for c in base_bgr)
            cv2.ellipse(
                plane,
                (cx - ax_min // 4, cy - ax_min // 4),
                (max(4, ax_maj // 3), max(3, ax_min // 3)),
                item.angle_deg,
                0,
                360,
                hi_bgr,
                -1,
                cv2.LINE_AA,
            )
            cv2.ellipse(gt_mask, (cx, cy), (ax_maj, ax_min), item.angle_deg, 0, 360, 255, -1)

        # Simulate realistic camera angle (mild 10-14 deg perspective tilt)
        src = np.float32([[0, 0], [WORKPLANE_W, 0], [WORKPLANE_W, WORKPLANE_H], [0, WORKPLANE_H]])
        dx = 22 + idx * 5
        dst = np.float32([[dx, 18], [WORKPLANE_W - dx + 8, 26], [WORKPLANE_W - 10, WORKPLANE_H - 12], [12, WORKPLANE_H - 16]])
        H_tilt = cv2.getPerspectiveTransform(src, dst)
        photo = cv2.warpPerspective(plane, H_tilt, (WORKPLANE_W, WORKPLANE_H), borderValue=(185, 188, 192))
        photo = np.clip(photo.astype(np.float32) + rng.normal(0, 2.5, photo.shape), 0, 255).astype(np.uint8)

        out_p = sample_dir / f"{tname}.png"
        cv2.imwrite(str(out_p), photo)
        trays_out.append(ProduceTrayGT(tname, out_p, photo, (gt_mask > 127).astype(np.uint8), items))

    return trays_out


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 900) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
