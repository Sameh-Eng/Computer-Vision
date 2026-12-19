"""Broadcast-angle futsal court frame generator with known ground-plane player/ball positions (Catalog #6)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

# Canonical top-down futsal court template: 40.0m x 20.0m mapped at 16 px/m + 40px margin -> 720 x 400 px
SCALE_PX_PER_M = 16.0
MARGIN_PX = 40
COURT_LEN_M = 40.0
COURT_WID_M = 20.0
TOP_W = int(COURT_LEN_M * SCALE_PX_PER_M + 2 * MARGIN_PX)  # 720
TOP_H = int(COURT_WID_M * SCALE_PX_PER_M + 2 * MARGIN_PX)  # 400


def meters_to_topdown_px(xm: float, ym: float) -> Tuple[float, float]:
    return MARGIN_PX + xm * SCALE_PX_PER_M, MARGIN_PX + ym * SCALE_PX_PER_M


def render_canonical_court_template(draw_grid: bool = True) -> np.ndarray:
    """Render clean 720x400 top-down futsal pitch template (white lines on emerald turf)."""
    pitch = np.full((TOP_H, TOP_W, 3), (62, 138, 72), dtype=np.uint8)
    if draw_grid:
        for s in range(0, int(COURT_LEN_M), 4):
            x0 = int(MARGIN_PX + s * SCALE_PX_PER_M)
            x1 = int(MARGIN_PX + min(COURT_LEN_M, s + 2) * SCALE_PX_PER_M)
            pitch[MARGIN_PX : TOP_H - MARGIN_PX, x0:x1] = (56, 128, 66)

    x_l, y_t = MARGIN_PX, MARGIN_PX
    x_r, y_b = TOP_W - MARGIN_PX, TOP_H - MARGIN_PX
    mid_x, mid_y = (x_l + x_r) // 2, (y_t + y_b) // 2

    # Outer touchlines & goal lines + halfway line + center circle + penalty boxes
    cv2.rectangle(pitch, (x_l, y_t), (x_r, y_b), (245, 248, 245), 4)
    cv2.line(pitch, (mid_x, y_t), (mid_x, y_b), (245, 248, 245), 4)
    cv2.circle(pitch, (mid_x, mid_y), int(3.0 * SCALE_PX_PER_M), (245, 248, 245), 3, cv2.LINE_AA)
    cv2.rectangle(pitch, (x_l, mid_y - 88), (x_l + 96, mid_y + 88), (245, 248, 245), 3)
    cv2.rectangle(pitch, (x_r - 96, mid_y - 88), (x_r, mid_y + 88), (245, 248, 245), 3)
    return pitch


@dataclass
class BroadcastFrameGT:
    name: str
    broadcast_bgr: np.ndarray
    H_top_to_broad: np.ndarray
    players_team_a_m: List[Tuple[float, float]]
    players_team_b_m: List[Tuple[float, float]]
    ball_m: Tuple[float, float]
    players_img_px: List[Tuple[float, float, int]]  # (u, v, team_id: 0=A, 1=B, 2=Ball)


def generate_broadcast_court_frames(sample_dir: Path, seed: int = 33) -> List[BroadcastFrameGT]:
    """Generate 3 broadcast-stand perspective frames of tactical futsal play with exact ground-truth positions."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)
    base_court = render_canonical_court_template(draw_grid=True)

    # Outer boundary corners in top-down template coordinates: TL, TR, BR, BL
    src_outer = np.float32(
        [
            [MARGIN_PX, MARGIN_PX],
            [TOP_W - MARGIN_PX, MARGIN_PX],
            [TOP_W - MARGIN_PX, TOP_H - MARGIN_PX],
            [MARGIN_PX, TOP_H - MARGIN_PX],
        ]
    )

    cam_quads = [
        ("play_01_build_up", np.float32([[185, 118], [625, 122], [758, 412], [46, 408]])),
        ("play_02_midfield_press", np.float32([[168, 125], [612, 115], [768, 405], [58, 416]])),
        ("play_03_counter_attack", np.float32([[196, 114], [636, 126], [748, 415], [38, 404]])),
    ]

    formations = [
        (
            [(3.0, 10.0), (10.5, 4.5), (11.0, 15.2), (18.5, 8.2), (22.0, 12.8)],
            [(37.0, 10.0), (29.5, 5.5), (28.0, 14.5), (23.5, 9.8), (19.5, 11.4)],
            (19.0, 8.6),
        ),
        (
            [(3.5, 10.2), (13.5, 3.8), (14.2, 16.0), (23.0, 7.4), (26.5, 13.5)],
            [(36.5, 9.8), (30.5, 6.2), (30.0, 13.8), (25.0, 9.2), (21.5, 12.0)],
            (23.4, 7.8),
        ),
        (
            [(4.2, 9.6), (17.5, 5.0), (18.8, 14.8), (29.0, 6.8), (32.5, 12.2)],
            [(36.8, 10.1), (33.5, 7.5), (33.0, 13.0), (28.5, 10.0), (24.0, 8.5)],
            (32.0, 11.8),
        ),
    ]

    frames: List[BroadcastFrameGT] = []
    BW, BH = 800, 460
    for (name, dst_outer), (team_a, team_b, ball) in zip(cam_quads, formations):
        H = cv2.getPerspectiveTransform(src_outer, dst_outer)

        # Stadium stands & dark surround
        broad = np.full((BH, BW, 3), (48, 52, 60), dtype=np.uint8)
        broad[:95, :] = (36, 40, 48)
        warped_court = cv2.warpPerspective(base_court, H, (BW, BH))
        mask = cv2.warpPerspective(np.full((TOP_H, TOP_W), 255, dtype=np.uint8), H, (BW, BH))
        broad[mask > 127] = warped_court[mask > 127]

        # Project player foot positions & draw upright player sprites + ball
        img_entities: List[Tuple[float, float, int]] = []
        all_ents = [(x, y, 0) for x, y in team_a] + [(x, y, 1) for x, y in team_b] + [(ball[0], ball[1], 2)]

        for xm, ym, tid in all_ents:
            tx, ty = meters_to_topdown_px(xm, ym)
            pt = np.float32([[[tx, ty]]])
            uv = cv2.perspectiveTransform(pt, H).ravel()
            u, v = float(uv[0]), float(uv[1])
            img_entities.append((u, v, tid))

        # Draw sorted back-to-front by image v
        for u, v, tid in sorted(img_entities, key=lambda e: e[1]):
            iu, iv = int(round(u)), int(round(v))
            if tid == 2:
                cv2.circle(broad, (iu, iv - 4), 5, (30, 225, 255), -1, cv2.LINE_AA)
                cv2.circle(broad, (iu, iv - 4), 5, (20, 20, 20), 1, cv2.LINE_AA)
            else:
                jersey = (45, 70, 235) if tid == 0 else (245, 190, 40)  # Red Team A vs Cyan/Blue Team B
                cv2.ellipse(broad, (iu, iv), (7, 3), 0, 0, 360, (30, 55, 32), -1)  # shadow at feet
                cv2.rectangle(broad, (iu - 5, iv - 22), (iu + 5, iv - 5), jersey, -1)
                cv2.circle(broad, (iu, iv - 26), 4, (210, 185, 165), -1)

        noisy = np.clip(broad.astype(np.float32) + rng.normal(0, 2.0, broad.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(sample_dir / f"{name}.png"), noisy)
        frames.append(
            BroadcastFrameGT(
                name=name,
                broadcast_bgr=noisy,
                H_top_to_broad=H,
                players_team_a_m=team_a,
                players_team_b_m=team_b,
                ball_m=ball,
                players_img_px=img_entities,
            )
        )
    return frames


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 850) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
