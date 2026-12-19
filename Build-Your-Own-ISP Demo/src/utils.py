"""14-bit RGGB Bayer RAW scene generator + simulated smartphone Auto-JPEG baseline (Catalog #11)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
import numpy as np
from PIL import Image

BLACK_LEVEL_14B = 512.0
WHITE_LEVEL_14B = 16383.0
SENSOR_NATIVE_GAINS = np.array([0.54, 1.00, 0.62], dtype=np.float32)  # R, G, B native QE
# Forward linear sRGB -> Camera native RGB crosstalk matrix (inverted by ISP CCM stage)
RGB_TO_CAM_MAT = np.array(
    [
        [0.84, 0.12, 0.04],
        [0.08, 0.86, 0.06],
        [0.05, 0.14, 0.81],
    ],
    dtype=np.float32,
)
CAM_TO_RGB_CCM = np.linalg.inv(RGB_TO_CAM_MAT).astype(np.float32)


@dataclass
class RawShotBundle:
    name: str
    gt_srgb_bgr: np.ndarray
    raw_14bit: np.ndarray
    phone_jpeg_bgr: np.ndarray


def _simulate_phone_auto_jpeg(gt_bgr: np.ndarray) -> np.ndarray:
    """Simulate typical aggressive phone ISP JPEG: strong contrast S-curve, +25% saturation, unsharp haloing + JPEG Q=72."""
    hsv = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.28, 0, 255)
    sat_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) / 255.0
    # Aggressive S-curve crushes shadows & clips highlights slightly
    scurve = np.clip(0.5 + 0.56 * np.tanh(2.35 * (sat_bgr - 0.5)), 0.0, 1.0)
    u8 = np.clip(scurve * 255.0, 0, 255).astype(np.uint8)
    blur = cv2.GaussianBlur(u8, (0, 0), 1.4)
    oversharp = cv2.addWeighted(u8, 1.65, blur, -0.65, 0)
    ok, enc = cv2.imencode(".jpg", oversharp, [int(cv2.IMWRITE_JPEG_QUALITY), 74])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else oversharp


def generate_bundled_raw_shots(sample_dir: Path, seed: int = 110) -> List[RawShotBundle]:
    """Generate 3 diverse 14-bit RGGB RAW scenes + matching phone Auto-JPEG baselines."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)
    H, W = 320, 480
    scenes = []

    # Shot 1: Studio 24-patch ColorChecker + fine high-frequency resolution Siemens star / stripes
    s1 = np.full((H, W, 3), (52, 54, 58), dtype=np.uint8)
    palette = [
        (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
        (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
        (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
        (242, 242, 240), (198, 198, 198), (158, 158, 158), (120, 120, 120), (84, 84, 84), (50, 50, 50),
    ]
    for idx, (R, G, B) in enumerate(palette):
        r, c = divmod(idx, 6)
        x0, y0 = 18 + c * 56, 22 + r * 58
        cv2.rectangle(s1, (x0, y0), (x0 + 46, y0 + 46), (B, G, R), -1)
    # Fine 2px resolution bars on right panel (reveals bilinear zippering vs Malvar edge-aware demosaicing!)
    for k in range(28):
        bx = 365 + k * 3
        cv2.line(s1, (bx, 24), (bx, 150), (238, 240, 242) if k % 2 == 0 else (28, 30, 34), 1)
    for k in range(28):
        by = 170 + k * 3
        cv2.line(s1, (365, by), (455, by), (238, 240, 242) if k % 2 == 0 else (28, 30, 34), 1)
    cv2.putText(s1, "14-BIT RAW ISP CHART", (18, 294), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 238, 240), 2, cv2.LINE_AA)
    scenes.append(("shot_01_color_resolution_chart", s1))

    # Shot 2: Cairo Sunset Nile Archway
    s2 = np.zeros((H, W, 3), dtype=np.uint8)
    for y in range(H):
        t = y / float(H)
        s2[y, :] = (int(95 + 85 * (1 - t)), int(115 + 75 * np.sin(np.pi * t)), int(235 - 95 * t))
    cv2.circle(s2, (355, 92), 34, (150, 230, 255), -1, cv2.LINE_AA)
    cv2.rectangle(s2, (0, 210), (W, H), (82, 74, 68), -1)
    for ax in range(45, 440, 95):
        cv2.ellipse(s2, (ax + 32, 210), (32, 48), 0, 180, 360, (48, 52, 62), -1)
        cv2.rectangle(s2, (ax - 8, 155), (ax + 8, 240), (62, 72, 86), -1)
    scenes.append(("shot_02_cairo_sunset_arch", s2))

    # Shot 3: Campus Botanical Courtyard
    s3 = np.full((H, W, 3), (205, 192, 165), dtype=np.uint8)
    cv2.rectangle(s3, (0, 175), (W, H), (84, 148, 76), -1)
    for cx in range(60, 440, 85):
        cv2.circle(s3, (cx, 135), 42, (56, 138, 64), -1)
        cv2.circle(s3, (cx + 12, 122), 14, (45, 72, 218), -1)
    scenes.append(("shot_03_campus_courtyard", s3))

    bundles: List[RawShotBundle] = []
    for name, srgb_bgr in scenes:
        lin_rgb = np.power(srgb_bgr[:, :, ::-1].astype(np.float32) / 255.0, 2.2)
        cam_rgb = np.einsum("ij,hwj->hwi", RGB_TO_CAM_MAT, lin_rgb) * SENSOR_NATIVE_GAINS[None, None, :]

        bayer = np.zeros((H, W), dtype=np.float32)
        bayer[0::2, 0::2] = cam_rgb[0::2, 0::2, 0]
        bayer[0::2, 1::2] = cam_rgb[0::2, 1::2, 1]
        bayer[1::2, 0::2] = cam_rgb[1::2, 0::2, 1]
        bayer[1::2, 1::2] = cam_rgb[1::2, 1::2, 2]

        raw_f = BLACK_LEVEL_14B + bayer * (WHITE_LEVEL_14B - BLACK_LEVEL_14B)
        raw_f += rng.normal(0.0, 14.0, size=raw_f.shape).astype(np.float32)
        raw_u16 = np.clip(np.round(raw_f), 0, 16383).astype(np.uint16)

        phone_jpg = _simulate_phone_auto_jpeg(srgb_bgr)
        np.save(sample_dir / f"{name}_raw14.npy", raw_u16)
        cv2.imwrite(str(sample_dir / f"{name}_phone_auto.jpg"), phone_jpg)
        cv2.imwrite(str(sample_dir / f"{name}_reference.png"), srgb_bgr)
        bundles.append(RawShotBundle(name, srgb_bgr, raw_u16, phone_jpg))

    return bundles


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 850) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
