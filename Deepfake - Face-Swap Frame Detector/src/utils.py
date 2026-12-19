"""Multi-frame Real vs. Face-Swap Video Clip Generator (with realistic blending-seam, chroma & DCT swap artifacts)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

FRAME_SIZE = 96
ROI_SIZE = 64


def _render_portrait_frame(
    rng: np.random.Generator,
    person_seed: int,
    is_fake: bool,
    frame_jitter: Tuple[int, int] = (0, 0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize a 96x96 portrait video frame + ground-truth manipulation artifact mask (64x64 face crop space)."""
    p_rng = np.random.default_rng(person_seed)
    canvas = np.full((FRAME_SIZE, FRAME_SIZE, 3), (int(p_rng.integers(45, 95)), int(p_rng.integers(55, 105)), int(p_rng.integers(60, 110))), dtype=np.uint8)

    cx = 48 + frame_jitter[0]
    cy = 50 + frame_jitter[1]

    # Natural skin tone (BGR) + consistent directional illumination gradient + natural skin micro-pore texture
    base_b = int(p_rng.integers(112, 158))
    base_g = int(p_rng.integers(142, 188))
    base_r = int(p_rng.integers(182, 226))
    skin_col = (base_b, base_g, base_r)

    # Hair & neck silhouette
    cv2.ellipse(canvas, (cx, cy - 8), (29, 34), 0, 0, 360, (32, 36, 44), -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (cx - 11, cy + 20), (cx + 11, cy + 42), (base_b - 18, base_g - 18, base_r - 18), -1)
    # Outer head / jawline
    cv2.ellipse(canvas, (cx, cy), (24, 30), 0, 0, 360, skin_col, -1, cv2.LINE_AA)

    # Consistent directional lighting across natural face + fine skin micro-texture everywhere
    yy, xx = np.meshgrid(np.linspace(-1, 1, FRAME_SIZE), np.linspace(-1, 1, FRAME_SIZE), indexing="ij")
    light_dir = float(p_rng.choice([-1.0, 1.0]))
    shading = (1.0 + 0.14 * light_dir * xx - 0.06 * yy).astype(np.float32)
    micro_tex = rng.normal(0.0, 3.8, size=(FRAME_SIZE, FRAME_SIZE, 3)).astype(np.float32)
    canvas_f = canvas.astype(np.float32) * shading[:, :, None] + micro_tex

    # Facial landmarks (eyes, eyebrows, nose bridge, mouth)
    face_img = np.clip(canvas_f, 0, 255).astype(np.uint8)
    for ex in (cx - 9, cx + 9):
        cv2.ellipse(face_img, (ex, cy - 6), (5, 3), 0, 0, 360, (238, 240, 242), -1, cv2.LINE_AA)
        cv2.circle(face_img, (ex, cy - 6), 2, (42, 36, 30), -1, cv2.LINE_AA)
        cv2.line(face_img, (ex - 5, cy - 11), (ex + 5, cy - 11), (38, 34, 30), 2, cv2.LINE_AA)
    cv2.line(face_img, (cx, cy - 5), (cx - 1, cy + 6), (base_b - 25, base_g - 25, base_r - 22), 2, cv2.LINE_AA)
    cv2.ellipse(face_img, (cx, cy + 14), (8, 3), 0, 0, 180, (95, 85, 175), 2, cv2.LINE_AA)

    artifact_mask = np.zeros((FRAME_SIZE, FRAME_SIZE), dtype=np.float32)
    if is_fake:
        # Inject authentic Face-Swap neural splice signatures inside inner-face oval:
        # 1) Opposite lighting / subtle color-temperature shift on spliced inner face mask
        # 2) Over-smoothed autoencoder skin (loss of high-frequency pore variance inside swap mask) + 4x4 block quant
        # 3) Subtle splice seam boundary step along inner oval perimeter!
        inner_mask = np.zeros((FRAME_SIZE, FRAME_SIZE), dtype=np.uint8)
        cv2.ellipse(inner_mask, (cx, cy + 2), (17, 21), 0, 0, 360, 255, -1)

        spliced = cv2.GaussianBlur(face_img, (5, 5), 1.3).astype(np.float32)
        # Mismatched source-video illumination direction + slight chroma shift
        opp_shade = (1.0 - 0.16 * light_dir * xx).astype(np.float32)
        spliced[:, :, 0] *= 1.07 * opp_shade
        spliced[:, :, 2] *= 0.94 * opp_shade

        # 4x4 autoencoder upsampling grid residual inside swapped face
        small = cv2.resize(np.clip(spliced, 0, 255).astype(np.uint8), (FRAME_SIZE // 2, FRAME_SIZE // 2), interpolation=cv2.INTER_LINEAR)
        spliced_u8 = cv2.resize(small, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_NEAREST)

        alpha = (cv2.GaussianBlur(inner_mask, (5, 5), 1.1).astype(np.float32) / 255.0)[:, :, None]
        face_img = np.clip(face_img.astype(np.float32) * (1.0 - alpha) + spliced_u8.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        artifact_mask = alpha[:, :, 0]

    # Mild global video compression noise on ALL frames (both real and fake) so trivial noise detector doesn't cheat
    face_img = np.clip(face_img.astype(np.float32) + rng.normal(0, 2.2, face_img.shape), 0, 255).astype(np.uint8)
    return face_img, artifact_mask


def detect_and_crop_face_roi(frame_bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Skin-chromaticity YCrCb face detector returning tight 64x64 face ROI & bounding box."""
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycrcb, (40, 130, 75), (250, 178, 132))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        bx, by, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        cx, cy = bx + bw // 2, by + bh // 2
    else:
        cx, cy = FRAME_SIZE // 2, FRAME_SIZE // 2

    half = ROI_SIZE // 2
    x0 = int(np.clip(cx - half, 0, FRAME_SIZE - ROI_SIZE))
    y0 = int(np.clip(cy - half, 0, FRAME_SIZE - ROI_SIZE))
    crop = frame_bgr[y0 : y0 + ROI_SIZE, x0 : x0 + ROI_SIZE]
    return crop, (x0, y0, ROI_SIZE, ROI_SIZE)


@dataclass
class VideoClipSample:
    clip_id: str
    is_fake: int  # 0=Real, 1=Manipulated
    frames_bgr: List[np.ndarray]
    crops_chw: np.ndarray
    gt_seam_mask_64: np.ndarray


def generate_deepfake_video_dataset(
    sample_dir: Path,
    n_train_clips: int = 36,
    n_test_clips: int = 16,
    frames_per_clip: int = 7,
    seed: int = 150,
) -> Tuple[np.ndarray, np.ndarray, List[VideoClipSample]]:
    """Generate multi-frame Real & Face-Swap video clips (odd frames_per_clip=7 for unambiguous majority voting)."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)

    x_tr, y_tr = [], []
    for i in range(n_train_clips):
        lbl = i % 2
        p_seed = 1000 + i
        for f in range(frames_per_clip):
            jx, jy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            frm, _ = _render_portrait_frame(rng, p_seed, bool(lbl), (jx, jy))
            crop, _ = detect_and_crop_face_roi(frm)
            x_tr.append((crop[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1))
            y_tr.append(lbl)

    test_clips: List[VideoClipSample] = []
    for i in range(n_test_clips):
        lbl = i % 2
        p_seed = 5000 + i
        frames_bgr, crops_chw = [], []
        mask64 = np.zeros((ROI_SIZE, ROI_SIZE), dtype=np.float32)
        for f in range(frames_per_clip):
            jx, jy = int(rng.integers(-2, 3)), int(rng.integers(-2, 3))
            frm, full_m = _render_portrait_frame(rng, p_seed, bool(lbl), (jx, jy))
            crop, (x0, y0, rw, rh) = detect_and_crop_face_roi(frm)
            if f == 0:
                mask64 = full_m[y0 : y0 + rh, x0 : x0 + rw]
            frames_bgr.append(frm)
            crops_chw.append((crop[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1))

        tag = "fake_swap" if lbl == 1 else "real_auth"
        cid = f"clip_{i + 1:02d}_{tag}"
        if i < 4:
            strip = np.hstack(frames_bgr[:4])
            cv2.imwrite(str(sample_dir / f"{cid}_strip.png"), strip)
        test_clips.append(VideoClipSample(cid, lbl, frames_bgr, np.stack(crops_chw), mask64))

    return np.stack(x_tr), np.array(y_tr, dtype=np.int64), test_clips


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 850) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
