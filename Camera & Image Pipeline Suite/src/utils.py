"""Sample data synthesis and GIF/plotting utilities for Camera & Image Pipeline Suite (Milestone 2)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image


def generate_panorama_pair(sample_dir: Path, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Render a detailed architectural campus scene and slice two overlapping perspective views."""
    rng = np.random.default_rng(seed)
    W, H = 920, 400
    scene = np.zeros((H, W, 3), dtype=np.uint8)

    # Sky gradient
    for y in range(220):
        t = y / 220.0
        scene[y, :] = (int(235 - 55 * t), int(185 - 30 * t), int(125 + 55 * t))
    # Courtyard stone pavement with grid texture
    scene[220:, :] = (168, 178, 188)
    for y in range(225, H, 18):
        cv2.line(scene, (0, y), (W, y), (142, 152, 162), 1)
    for x in range(0, W, 34):
        cv2.line(scene, (x, 220), (int((x - W / 2) * 1.45 + W / 2), H), (140, 150, 160), 1)

    # Campus facade buildings, arches, windows, pillars (rich SIFT keypoints!)
    cv2.rectangle(scene, (60, 75), (860, 225), (170, 192, 214), -1)
    cv2.rectangle(scene, (60, 75), (860, 92), (120, 140, 165), -1)
    for ax in range(95, 835, 68):
        cv2.rectangle(scene, (ax, 102), (ax + 40, 145), (72, 88, 108), -1)
        cv2.line(scene, (ax + 20, 102), (ax + 20, 145), (195, 205, 215), 1)
        cv2.line(scene, (ax, 123), (ax + 40, 123), (195, 205, 215), 1)
        # Ground-floor archways
        cv2.ellipse(scene, (ax + 20, 185), (20, 22), 0, 180, 360, (58, 66, 78), -1)
        cv2.rectangle(scene, (ax, 185), (ax + 40, 225), (58, 66, 78), -1)

    # Central clock tower & campus banner
    cv2.rectangle(scene, (415, 32), (505, 225), (152, 175, 198), -1)
    cv2.circle(scene, (460, 62), 20, (240, 244, 248), -1)
    cv2.circle(scene, (460, 62), 20, (60, 70, 85), 2)
    cv2.line(scene, (460, 62), (460, 47), (40, 45, 55), 2)
    cv2.line(scene, (460, 62), (473, 66), (40, 45, 55), 2)
    cv2.putText(scene, "MSA ENGINEERING", (386, 164), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (48, 62, 85), 2, cv2.LINE_AA)

    # Decorative stone texture & trees for unique local descriptors
    for _ in range(360):
        px = int(rng.integers(65, 855))
        py = int(rng.integers(78, 390))
        col = tuple(int(c) for c in rng.integers(85, 225, size=3))
        cv2.circle(scene, (px, py), int(rng.integers(1, 4)), col, -1)

    left_img = scene[20:380, 40:560].copy()
    src_pts = np.float32([[350, 20], [870, 20], [870, 380], [350, 380]])
    dst_pts = np.float32([[12, 14], [508, 28], [496, 352], [4, 344]])
    H_right = cv2.getPerspectiveTransform(src_pts, dst_pts)
    right_img = cv2.warpPerspective(scene, H_right, (520, 360))

    sample_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sample_dir / "pano_left.png"), left_img)
    cv2.imwrite(str(sample_dir / "pano_right.png"), right_img)
    return left_img, right_img


def generate_chessboard_views(
    sample_dir: Path,
    pattern_size: Tuple[int, int] = (8, 6),
    n_views: int = 8,
    seed: int = 7,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Synthesize perspective-tilted + radially-distorted chessboard views with known camera intrinsics."""
    rng = np.random.default_rng(seed)
    img_w, img_h = 640, 480
    K_gt = np.array([[540.0, 0.0, 320.0], [0.0, 540.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_gt = np.array([-0.22, 0.065, 0.0008, -0.0005, 0.0], dtype=np.float64)

    cols_inner, rows_inner = pattern_size
    sq_total_x = cols_inner + 1  # 9 squares
    sq_total_y = rows_inner + 1  # 7 squares
    sq_size = 26.0  # mm

    # Dense planar sampling grid to render smooth radially-distorted board
    board_tex = np.full((380, 480, 3), 245, dtype=np.uint8)
    pad = 25
    cell_px = 45
    for r in range(sq_total_y):
        for c in range(sq_total_x):
            if (r + c) % 2 == 0:
                x0 = pad + c * cell_px
                y0 = pad + r * cell_px
                board_tex[y0 : y0 + cell_px, x0 : x0 + cell_px] = (24, 26, 30)

    # Physical 3D coordinates of board texture corners centered around origin
    bw_mm = sq_total_x * sq_size
    bh_mm = sq_total_y * sq_size
    tex_h, tex_w = board_tex.shape[:2]

    yy, xx = np.meshgrid(np.arange(tex_h), np.arange(tex_w), indexing="ij")
    X_mm = ((xx - pad) / float(cell_px)) * sq_size - bw_mm / 2.0
    Y_mm = ((yy - pad) / float(cell_px)) * sq_size - bh_mm / 2.0
    pts_3d = np.stack([X_mm.ravel(), Y_mm.ravel(), np.zeros(X_mm.size)], axis=-1).astype(np.float64)

    views: List[np.ndarray] = []
    angles = [
        (0.18, -0.22, 0.05, -24, -12, 430),
        (-0.22, 0.16, -0.08, 20, -16, 445),
        (0.25, 0.20, 0.12, -16, 18, 450),
        (-0.19, -0.24, -0.10, 22, 14, 435),
        (0.08, 0.30, 0.04, -28, 4, 460),
        (0.28, -0.08, -0.14, 10, -20, 440),
        (-0.26, 0.05, 0.15, -8, 22, 455),
        (0.04, -0.05, 0.02, 0, 0, 415),
    ][:n_views]

    for idx, (rx, ry, rz, tx, ty, tz) in enumerate(angles):
        rvec = np.array([rx, ry, rz], dtype=np.float64)
        tvec = np.array([tx, ty, tz], dtype=np.float64)
        proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K_gt, dist_gt)
        uv = proj.reshape(tex_h, tex_w, 2)

        canvas = np.full((img_h, img_w, 3), (192, 198, 205), dtype=np.uint8)
        ui = np.round(uv[:, :, 0]).astype(np.int32)
        vi = np.round(uv[:, :, 1]).astype(np.int32)
        valid = (ui >= 0) & (ui < img_w) & (vi >= 0) & (vi < img_h)
        canvas[vi[valid], ui[valid]] = board_tex[valid]
        # Close tiny 1px forward-splat holes with median smoothing
        canvas = cv2.medianBlur(canvas, 3)
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.55)
        noise = rng.normal(0, 1.5, size=canvas.shape).astype(np.float32)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        views.append(canvas)
        if idx < 2:
            cv2.imwrite(str(sample_dir / f"calib_board_{idx + 1:02d}.png"), canvas)

    return views, K_gt, dist_gt


def generate_color_reference_and_raw(
    sample_dir: Path, seed: int = 99
) -> Tuple[np.ndarray, np.ndarray]:
    """Create a 24-patch MacBeth-style color & detail target and simulate a 12-bit RGGB Bayer RAW sensor mosaic."""
    rng = np.random.default_rng(seed)
    H, W = 320, 440
    srgb = np.full((H, W, 3), (45, 48, 54), dtype=np.uint8)

    patches_rgb = [
        (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
        (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
        (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
        (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
    ]
    idx = 0
    for r in range(4):
        for c in range(6):
            R, G, B = patches_rgb[idx]
            idx += 1
            x0 = 22 + c * 68
            y0 = 24 + r * 68
            cv2.rectangle(srgb, (x0, y0), (x0 + 56, y0 + 56), (B, G, R), -1)

    cv2.putText(srgb, "CSE381 RAW BAYER 12-BIT ISP TARGET", (48, 308), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 238, 242), 1, cv2.LINE_AA)

    # Convert ground-truth sRGB -> linear RGB
    lin_rgb = np.power(srgb[:, :, ::-1].astype(np.float32) / 255.0, 2.2)

    # Simulate camera sensor illuminant sensitivity (green channel ~1.85x stronger than R/B before WB)
    sensor_gains = np.array([0.58, 1.00, 0.64], dtype=np.float32)  # R, G, B native response
    sensor_rgb = lin_rgb * sensor_gains[None, None, :]

    # Sample RGGB Bayer mosaic in 12-bit [0..4095] with black_level = 256
    black_level = 256.0
    white_level = 4095.0
    bayer = np.zeros((H, W), dtype=np.float32)
    bayer[0::2, 0::2] = sensor_rgb[0::2, 0::2, 0]  # R
    bayer[0::2, 1::2] = sensor_rgb[0::2, 1::2, 1]  # Gr
    bayer[1::2, 0::2] = sensor_rgb[1::2, 0::2, 1]  # Gb
    bayer[1::2, 1::2] = sensor_rgb[1::2, 1::2, 2]  # B

    raw_12bit = black_level + bayer * (white_level - black_level)
    raw_12bit += rng.normal(0.0, 6.5, size=raw_12bit.shape).astype(np.float32)
    raw_u16 = np.clip(np.round(raw_12bit), 0, 4095).astype(np.uint16)

    cv2.imwrite(str(sample_dir / "isp_ground_truth_srgb.png"), srgb)
    np.save(sample_dir / "simulated_bayer_12bit.npy", raw_u16)
    return srgb, raw_u16


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 750) -> None:
    """Export pipeline walkthrough frames to an animated GIF via Pillow."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_w, target_h = 720, 420
    pil_frames = []
    for f in frames_bgr:
        resized = cv2.resize(f, (target_w, target_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb).quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
