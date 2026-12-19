"""Synthetic angled 12-bay campus car-park generator, calibration helpers, and GIF/plot I/O."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image


WORLD_W = 1100
WORLD_H = 800
CAM_W = 960
CAM_H = 540


def get_lot_calibration() -> Dict[str, Any]:
    """Return world-plane bay definitions and 4-point camera homography landmarks."""
    world_corners = np.array(
        [
            [60.0, 40.0],
            [1040.0, 40.0],
            [1040.0, 760.0],
            [60.0, 760.0],
        ],
        dtype=np.float32,
    )
    cam_corners = np.array(
        [
            [185.0, 68.0],
            [775.0, 68.0],
            [935.0, 502.0],
            [25.0, 502.0],
        ],
        dtype=np.float32,
    )

    bay_width = 130.0
    x_start = 160.0
    bays_world: List[Dict[str, Any]] = []

    # Top row: B01 - B06
    for idx in range(6):
        x0 = x_start + idx * bay_width
        x1 = x0 + bay_width
        poly = [[x0, 88.0], [x1, 88.0], [x1, 292.0], [x0, 292.0]]
        bays_world.append({"id": f"B{idx + 1:02d}", "row": "North", "world_poly": poly})

    # Bottom row: B07 - B12
    for idx in range(6):
        x0 = x_start + idx * bay_width
        x1 = x0 + bay_width
        poly = [[x0, 508.0], [x1, 508.0], [x1, 712.0], [x0, 712.0]]
        bays_world.append({"id": f"B{idx + 7:02d}", "row": "South", "world_poly": poly})

    return {
        "world_size": [WORLD_W, WORLD_H],
        "camera_size": [CAM_W, CAM_H],
        "world_corners": world_corners.tolist(),
        "camera_corners": cam_corners.tolist(),
        "bays": bays_world,
    }


def _build_base_world_lot(rng: np.random.Generator) -> np.ndarray:
    """Render high-detail top-down asphalt parking lot before perspective warping."""
    lot = np.full((WORLD_H, WORLD_W, 3), (58, 60, 63), dtype=np.uint8)

    # Campus greenery & concrete sidewalk border
    lot[:45, :] = (52, 92, 48)
    lot[755:, :] = (52, 92, 48)
    lot[:, :65] = (52, 92, 48)
    lot[:, 1035:] = (52, 92, 48)
    cv2.rectangle(lot, (65, 45), (1035, 755), (145, 148, 150), thickness=12)

    # Multi-scale asphalt aggregate texture
    fine_noise = rng.normal(0.0, 5.5, size=(WORLD_H, WORLD_W, 1))
    coarse = rng.normal(0.0, 4.0, size=(WORLD_H // 8, WORLD_W // 8))
    coarse_up = cv2.resize(coarse, (WORLD_W, WORLD_H), interpolation=cv2.INTER_CUBIC)[..., None]
    textured = np.clip(lot.astype(np.float32) + fine_noise + coarse_up, 20, 235).astype(np.uint8)

    # Subtle tire-wear tracks along central driving aisle
    wear = textured.astype(np.float32)
    wear[345:375, 110:990] *= 0.94
    wear[425:455, 110:990] *= 0.94
    lot = np.clip(wear, 0, 255).astype(np.uint8)

    # Central driving lane dashed yellow line
    for x in range(120, 980, 70):
        cv2.line(lot, (x, 400), (x + 38, 400), (65, 185, 225), thickness=4, lineType=cv2.LINE_AA)

    # Painted white bay lines, wheel stops, and bay numbers
    calib = get_lot_calibration()
    for i, bay in enumerate(calib["bays"]):
        pts = np.array(bay["world_poly"], dtype=np.int32)
        x0, y0 = pts[0]
        x1, y1 = pts[2]
        if bay["row"] == "North":
            cv2.line(lot, (x0, y0), (x1, y0), (228, 230, 232), 4)
            cv2.line(lot, (x0, y0), (x0, y1), (228, 230, 232), 4)
            if i == 5:
                cv2.line(lot, (x1, y0), (x1, y1), (228, 230, 232), 4)
            # Concrete wheel stop
            cv2.rectangle(lot, (x0 + 22, y0 + 18), (x1 - 22, y0 + 30), (175, 178, 180), -1)
            cv2.putText(
                lot,
                bay["id"],
                (x0 + 36, y1 - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (170, 175, 178),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.line(lot, (x0, y1), (x1, y1), (228, 230, 232), 4)
            cv2.line(lot, (x0, y0), (x0, y1), (228, 230, 232), 4)
            if i == 11:
                cv2.line(lot, (x1, y0), (x1, y1), (228, 230, 232), 4)
            cv2.rectangle(lot, (x0 + 22, y1 - 30), (x1 - 22, y1 - 18), (175, 178, 180), -1)
            cv2.putText(
                lot,
                bay["id"],
                (x0 + 36, y0 + 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (170, 175, 178),
                2,
                cv2.LINE_AA,
            )

    return lot


CAR_PALETTE_BGR: List[Tuple[int, int, int]] = [
    (210, 214, 218),  # Silver metallic
    (42, 52, 175),    # Crimson red
    (165, 92, 35),    # Deep royal blue
    (235, 238, 240),  # Pearl white
    (44, 48, 52),     # Charcoal dark gray
    (58, 122, 62),    # Forest green
    (70, 138, 195),   # Champagne bronze
    (130, 135, 142),  # Slate gray
    (48, 85, 195),    # Sunset orange-red
    (145, 118, 52),   # Steel teal
    (192, 198, 205),  # Ice silver
    (65, 55, 95),     # Burgundy
]


def _draw_vehicle_world(
    canvas: np.ndarray,
    center_xy: Tuple[float, float],
    color_bgr: Tuple[int, int, int],
    facing_north: bool = True,
    shadow_dx: int = 12,
    shadow_dy: int = 10,
    horizontal: bool = False,
) -> None:
    """Draw a realistic top-down vehicle with drop shadow, windshields, roof, and trim."""
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    if horizontal:
        half_w, half_h = 74, 38
    else:
        half_w, half_h = 40, 74

    # Cast drop shadow (blended darkening)
    sx0 = max(0, cx - half_w + shadow_dx)
    sy0 = max(0, cy - half_h + shadow_dy)
    sx1 = min(canvas.shape[1], cx + half_w + shadow_dx)
    sy1 = min(canvas.shape[0], cy + half_h + shadow_dy)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0:sy1, sx0:sx1] = (canvas[sy0:sy1, sx0:sx1].astype(np.float32) * 0.48).astype(np.uint8)

    # Tires
    if not horizontal:
        for tx in (cx - half_w - 3, cx + half_w - 3):
            for ty in (cy - half_h + 14, cy + half_h - 32):
                cv2.rectangle(canvas, (tx, ty), (tx + 6, ty + 18), (22, 22, 24), -1)
    else:
        for ty in (cy - half_h - 3, cy + half_h - 3):
            for tx in (cx - half_w + 14, cx + half_w - 32):
                cv2.rectangle(canvas, (tx, ty), (tx + 18, ty + 6), (22, 22, 24), -1)

    # Main body chassis + metallic outline
    x0, y0 = cx - half_w, cy - half_h
    x1, y1 = cx + half_w, cy + half_h
    cv2.rectangle(canvas, (x0, y0), (x1, y1), color_bgr, -1)
    darker = tuple(max(15, int(c * 0.68)) for c in color_bgr)
    lighter = tuple(min(252, int(c * 1.18 + 18)) for c in color_bgr)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), darker, 2, lineType=cv2.LINE_AA)

    if not horizontal:
        # Front & rear windshields (dark tinted glass + diagonal glare streak)
        if facing_north:
            fw_y0, fw_y1 = y0 + 22, y0 + 46
            rw_y0, rw_y1 = y1 - 42, y1 - 20
            hl_y = y0 + 4
            tl_y = y1 - 6
        else:
            fw_y0, fw_y1 = y1 - 46, y1 - 22
            rw_y0, rw_y1 = y0 + 20, y0 + 42
            hl_y = y1 - 6
            tl_y = y0 + 4

        cv2.rectangle(canvas, (x0 + 7, fw_y0), (x1 - 7, fw_y1), (36, 42, 48), -1)
        cv2.line(canvas, (x0 + 12, fw_y0 + 4), (x0 + 30, fw_y1 - 4), (115, 130, 140), 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0 + 9, rw_y0), (x1 - 9, rw_y1), (34, 38, 44), -1)

        # Roof panel highlight
        roof_y0 = min(fw_y1, rw_y1) if facing_north else rw_y1
        roof_y1 = rw_y0 if facing_north else fw_y0
        cv2.rectangle(canvas, (x0 + 9, roof_y0 + 2), (x1 - 9, roof_y1 - 2), lighter, -1)
        cv2.rectangle(canvas, (x0 + 9, roof_y0 + 2), (x1 - 9, roof_y1 - 2), darker, 1)

        # Hood crease lines
        if facing_north:
            cv2.line(canvas, (x0 + 12, y0 + 6), (x0 + 16, fw_y0), darker, 1, cv2.LINE_AA)
            cv2.line(canvas, (x1 - 12, y0 + 6), (x1 - 16, fw_y0), darker, 1, cv2.LINE_AA)
        else:
            cv2.line(canvas, (x0 + 12, y1 - 6), (x0 + 16, fw_y1), darker, 1, cv2.LINE_AA)
            cv2.line(canvas, (x1 - 12, y1 - 6), (x1 - 16, fw_y1), darker, 1, cv2.LINE_AA)

        # Headlights & taillights
        cv2.rectangle(canvas, (x0 + 6, hl_y), (x0 + 20, hl_y + 4), (215, 242, 252), -1)
        cv2.rectangle(canvas, (x1 - 20, hl_y), (x1 - 6, hl_y + 4), (215, 242, 252), -1)
        cv2.rectangle(canvas, (x0 + 6, tl_y), (x0 + 20, tl_y + 4), (35, 35, 215), -1)
        cv2.rectangle(canvas, (x1 - 20, tl_y), (x1 - 6, tl_y + 4), (35, 35, 215), -1)
    else:
        # Horizontal aisle vehicle passing through
        cv2.rectangle(canvas, (x1 - 46, y0 + 7), (x1 - 22, y1 - 7), (36, 42, 48), -1)
        cv2.rectangle(canvas, (x0 + 20, y0 + 9), (x0 + 42, y1 - 9), (34, 38, 44), -1)
        cv2.rectangle(canvas, (x0 + 44, y0 + 9), (x1 - 48, y1 - 9), lighter, -1)


def build_30frame_schedule() -> np.ndarray:
    """Return deterministic (30, 12) binary ground-truth occupancy matrix."""
    gt = np.zeros((30, 12), dtype=np.int32)
    # Stationary long-term parked cars + mid-clip arrivals & departures
    intervals = {
        0: [(0, 29)],            # B01: parked entire sequence (tests MOG2 absorption!)
        1: [(5, 23)],            # B02: arrives frame 5, departs frame 24
        2: [(0, 14), (21, 29)],  # B03: departs frame 15, new car arrives frame 21
        3: [],                   # B04: always free (experiences moving shadow + aisle clip)
        4: [(2, 29)],            # B05: arrives frame 2, stays parked
        5: [(0, 29)],            # B06: parked entire sequence
        6: [(8, 26)],            # B07: arrives frame 8, departs frame 27
        7: [(0, 18)],            # B08: parked from start, departs frame 19
        8: [(12, 29)],           # B09: arrives frame 12, stays parked
        9: [],                   # B10: always free (experiences aisle passerby clip)
        10: [(0, 29)],           # B11: parked entire sequence
        11: [(4, 15), (20, 29)], # B12: two distinct parking sessions
    }
    for bay_idx, spans in intervals.items():
        for t0, t1 in spans:
            gt[t0 : t1 + 1, bay_idx] = 1
    return gt


def _warp_world_to_camera(world_img: np.ndarray, H: np.ndarray, bg_cam: np.ndarray) -> np.ndarray:
    """Perspective-warp the world parking lot onto the elevated camera canvas."""
    warped = cv2.warpPerspective(
        world_img,
        H,
        (CAM_W, CAM_H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_TRANSPARENT,
        dst=bg_cam.copy(),
    )
    return warped


def generate_parking_sequence(sample_dir: Path, seed: int = 38107) -> Dict[str, Any]:
    """Generate the 30-frame angled parking sequence and save sample inputs."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    calib = get_lot_calibration()
    H, _ = cv2.findHomography(
        np.array(calib["world_corners"], dtype=np.float32),
        np.array(calib["camera_corners"], dtype=np.float32),
    )

    base_world = _build_base_world_lot(rng)

    # Static camera background (campus walkway, trees, distant building curb)
    bg_cam = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    for y in range(CAM_H):
        t = y / max(1, CAM_H - 1)
        bg_cam[y, :] = (
            int(44 + 22 * t),
            int(78 + 26 * t),
            int(46 + 24 * t),
        )
    # Distant campus wall strip at top
    cv2.rectangle(bg_cam, (0, 0), (CAM_W, 56), (118, 126, 134), -1)
    cv2.line(bg_cam, (0, 56), (CAM_W, 56), (82, 88, 92), 3)

    # Empty reference frame (calibrated morning baseline)
    empty_cam = _warp_world_to_camera(base_world, H, bg_cam)

    gt = build_30frame_schedule()
    frames: List[np.ndarray] = []

    # Precompute jittered parked offsets per bay for realism
    bay_offsets = rng.uniform(-5.0, 5.0, size=(12, 2))

    # Transient single-frame aisle vehicles clipping edge of empty bays B04 (idx 3) & B10 (idx 9)
    # to test raw single-frame flicker vs. hysteresis temporal smoothing
    transient_clips = {
        6: (3, (615.0, 315.0)),   # Passing car near B04 entrance at frame 6
        13: (9, (680.0, 484.0)),  # Passing car near B10 entrance at frame 13
        19: (3, (612.0, 313.0)),  # Passing car near B04 entrance at frame 19
        25: (9, (682.0, 486.0)),  # Passing car near B10 entrance at frame 25
    }

    for t in range(30):
        world_t = base_world.copy()
        shadow_dx = int(round(8 + 0.45 * t))
        shadow_dy = int(round(11 - 0.15 * t))

        # Draw parked cars according to GT schedule
        for bay_idx in range(12):
            if gt[t, bay_idx] == 1:
                poly = np.array(calib["bays"][bay_idx]["world_poly"], dtype=np.float32)
                cx = float(np.mean(poly[:, 0]) + bay_offsets[bay_idx, 0])
                cy = float(np.mean(poly[:, 1]) + bay_offsets[bay_idx, 1])
                facing_north = calib["bays"][bay_idx]["row"] == "North"
                color = CAR_PALETTE_BGR[(bay_idx + (1 if t > 18 and bay_idx in (2, 11) else 0)) % len(CAR_PALETTE_BGR)]
                _draw_vehicle_world(
                    world_t,
                    (cx, cy),
                    color,
                    facing_north=facing_north,
                    shadow_dx=shadow_dx,
                    shadow_dy=shadow_dy,
                )

        # Draw regular driving-aisle traffic (center lane y=400) or transient bay-edge clip
        if t in transient_clips:
            _, clip_xy = transient_clips[t]
            _draw_vehicle_world(
                world_t,
                clip_xy,
                (55, 175, 225),
                horizontal=True,
                shadow_dx=shadow_dx,
                shadow_dy=shadow_dy,
            )
        elif t % 5 == 2:
            aisle_x = 220.0 + (t * 24.0) % 660.0
            _draw_vehicle_world(
                world_t,
                (aisle_x, 400.0),
                (190, 195, 200),
                horizontal=True,
                shadow_dx=shadow_dx,
                shadow_dy=shadow_dy,
            )

        # Moving diagonal building/tree shadow sweeping across the parking lot
        yy, xx = np.mgrid[0:WORLD_H, 0:WORLD_W]
        diag = 0.72 * xx + 0.38 * yy
        band_center = 180.0 + t * 26.0
        dist_band = np.abs(diag - band_center)
        shadow_profile = np.clip((dist_band - 95.0) / 35.0, 0.0, 1.0)
        illum_factor = 0.60 + 0.40 * shadow_profile  # 40% darkening inside moving shadow band
        # Slight global cloud/sun drift across sequence
        global_gain = 1.0 + 0.035 * np.sin(2.0 * np.pi * t / 30.0)

        shaded = world_t.astype(np.float32) * illum_factor[..., None] * global_gain
        # Subtle blue shift inside outdoor shadow
        shadow_mask = 1.0 - shadow_profile
        shaded[..., 0] += shadow_mask * 7.0
        shaded[..., 2] -= shadow_mask * 6.0
        world_t = np.clip(shaded, 0, 255).astype(np.uint8)

        cam_frame = _warp_world_to_camera(world_t, H, bg_cam)

        # Realistic camera sensor Gaussian noise
        sensor_noise = rng.normal(0.0, 2.2, size=cam_frame.shape)
        cam_frame = np.clip(cam_frame.astype(np.float32) + sensor_noise, 0, 255).astype(np.uint8)
        frames.append(cam_frame)

    # Save sample inputs & calibration metadata
    cv2.imwrite(str(sample_dir / "empty_reference.png"), empty_cam)
    for key_t in (0, 9, 19, 29):
        cv2.imwrite(str(sample_dir / f"frame_{key_t:02d}.png"), frames[key_t])

    meta = {
        "calibration": calib,
        "num_frames": 30,
        "ground_truth_occupancy": gt.tolist(),
    }
    (sample_dir / "lot_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "empty_reference": empty_cam,
        "frames": frames,
        "ground_truth": gt,
        "calibration": calib,
        "homography": H,
    }


def simulate_full_day_occupancy(seed: int = 38177) -> Dict[str, Any]:
    """Simulate a full 16-hour campus day (06:00-22:00 every 15 min) of bay telemetry."""
    rng = np.random.default_rng(seed)
    n_steps = 65  # 06:00 to 22:00 at 15-min intervals
    hours = np.linspace(6.0, 22.0, n_steps)
    labels = [f"{int(h):02d}:{int(round((h % 1) * 60)):02d}" for h in hours]

    # Realistic university campus utilization curve (morning surge, midday peak, afternoon lab wave, evening clear)
    target_prob = (
        0.06
        + 0.84 * np.exp(-0.5 * ((hours - 11.75) / 2.35) ** 2)
        + 0.34 * np.exp(-0.5 * ((hours - 15.5) / 1.75) ** 2)
    )
    target_prob = np.clip(target_prob, 0.05, 0.94)

    bay_states = np.zeros((n_steps, 12), dtype=np.int32)
    for t in range(1, n_steps):
        p_occ = target_prob[t]
        for b in range(12):
            prev = bay_states[t - 1, b]
            if prev == 0:
                # Arrival hazard scaled to match target occupancy
                p_arrive = np.clip(0.32 * p_occ, 0.01, 0.45)
                bay_states[t, b] = 1 if rng.random() < p_arrive else 0
            else:
                # Departure hazard rises when target curve drops
                p_depart = np.clip(0.30 * (1.0 - p_occ) + 0.04, 0.03, 0.55)
                bay_states[t, b] = 0 if rng.random() < p_depart else 1

    # Ensure midday peak hits realistic campus peak (11/12 = 91.7%)
    peak_idx = int(np.argmin(np.abs(hours - 12.0)))
    bay_states[peak_idx, :11] = 1
    bay_states[peak_idx, 11] = 0

    occupied_counts = bay_states.sum(axis=1)
    occupancy_rates = (occupied_counts / 12.0) * 100.0

    return {
        "hours": hours,
        "time_labels": labels,
        "bay_states": bay_states,
        "occupied_counts": occupied_counts,
        "occupancy_rates": occupancy_rates,
    }


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 160) -> None:
    """Save BGR OpenCV frames as an animated looping GIF via Pillow."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames: List[Image.Image] = []
    for f in frames_bgr:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb).quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    pil_frames[0].save(
        str(out_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
