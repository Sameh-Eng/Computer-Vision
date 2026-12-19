"""Harsh outdoor sun/shadow pilgrim ID & luggage-tag generator + template glyph atlas for OCR benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

TAG_W = 480
TAG_H = 300
OCR_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"


def render_glyph_template(ch: str, box_w: int = 22, box_h: int = 32) -> np.ndarray:
    """Render binary canonical character glyph (white ink=255 on black=0) for deterministic template OCR."""
    patch = np.zeros((box_h, box_w), dtype=np.uint8)
    cv2.putText(patch, ch, (2, box_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.78, 255, 2, cv2.LINE_AA)
    _, bw = cv2.threshold(patch, 90, 255, cv2.THRESH_BINARY)
    return bw


def build_glyph_atlas() -> Dict[str, np.ndarray]:
    return {ch: render_glyph_template(ch) for ch in OCR_ALPHABET}


@dataclass
class PilgrimTagGT:
    name: str
    image_path: Path
    raw_photo_bgr: np.ndarray
    clean_tag_bgr: np.ndarray
    ocr_lines: List[Tuple[str, int, int]]  # (text_string, x0, y_baseline) inside canonical 480x300 tag
    gt_corners: np.ndarray


def generate_pilgrim_tags(sample_dir: Path, seed: int = 909) -> List[PilgrimTagGT]:
    """Generate 4 perspective-angled pilgrim ID/luggage tags under harsh split sunlight, deep shadow & color cast."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("tag_01_makkah_express", ["ID-HAJJ-84920", "GRP-B04-MINA", "GATE-17-JED"]),
        ("tag_02_madinah_transit", ["ID-UMRH-31507", "GRP-A12-HARAM", "GATE-09-MED"]),
        ("tag_03_arafat_shuttle", ["ID-HAJJ-67294", "GRP-C19-ARFT", "GATE-23-MZD"]),
        ("tag_04_zamzam_baggage", ["ID-BAGG-50418", "GRP-D08-AZIZ", "GATE-04-TML"]),
    ]

    out: List[PilgrimTagGT] = []
    CW, CH = 640, 440

    for idx, (name, lines) in enumerate(specs):
        tag = np.full((TAG_H, TAG_W, 3), (242, 244, 240), dtype=np.uint8)
        # Green header band inset slightly so white card perimeter is clean & sharp
        cv2.rectangle(tag, (10, 10), (TAG_W - 11, 56), (52, 118, 64), -1)
        cv2.putText(tag, "PILGRIM LOGISTICS ID TAG", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 248, 245), 2, cv2.LINE_AA)

        # Render fixed-pitch OCR fields so character boxes align deterministically
        ocr_meta: List[Tuple[str, int, int]] = []
        y_positions = [115, 172, 229]
        for txt, yb in zip(lines, y_positions):
            x0 = 26
            ocr_meta.append((txt, x0, yb))
            for k, ch in enumerate(txt):
                cx = x0 + k * 24
                cv2.putText(tag, ch, (cx + 2, yb), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (24, 26, 30), 2, cv2.LINE_AA)

        # Barcode strip on right margin
        for bx in range(375, 455, 5):
            w_bar = 2 if (bx // 5) % 2 == 0 else 3
            cv2.rectangle(tag, (bx, 82), (bx + w_bar, 250), (28, 30, 34), -1)

        # Perspective warp onto dark navy-slate suitcase fabric background
        bg = np.full((CH, CW, 3), (112, 56, 38), dtype=np.uint8)
        for gx in range(0, CW, 24):
            cv2.line(bg, (gx, 0), (gx, CH), (98, 48, 32), 1)

        src = np.float32([[0, 0], [TAG_W, 0], [TAG_W, TAG_H], [0, TAG_H]])
        offsets = [
            np.float32([[72, 58], [568, 42], [584, 372], [56, 386]]),
            np.float32([[58, 44], [574, 68], [556, 388], [76, 366]]),
            np.float32([[82, 64], [562, 48], [578, 382], [62, 374]]),
            np.float32([[64, 50], [580, 62], [560, 378], [72, 390]]),
        ][idx]
        H_p = cv2.getPerspectiveTransform(src, offsets)
        warped = cv2.warpPerspective(tag, H_p, (CW, CH))
        m_tag = cv2.warpPerspective(np.full((TAG_H, TAG_W), 255, dtype=np.uint8), H_p, (CW, CH))
        bg[m_tag > 127] = warped[m_tag > 127]

        # Apply harsh outdoor split sunlight (1.18x warm desert sun) vs deep shadow (0.19x cool blue shadow)
        yy, xx = np.meshgrid(np.arange(CH, dtype=np.float32), np.arange(CW, dtype=np.float32), indexing="ij")
        angle_rad = 0.55 + idx * 0.35
        proj = (xx - CW * 0.48) * np.cos(angle_rad) + (yy - CH * 0.50) * np.sin(angle_rad)
        # Sharp sigmoid shadow transition (~14px penumbra)
        sun_frac = 1.0 / (1.0 + np.exp(-proj / 11.0))  # 0 in deep shadow, 1 in harsh sun

        # Color-temperature cast: deep shadow is dim bluish, sunlit zone is bright warm amber + glare hotspot
        gain_b = 0.25 + 0.72 * sun_frac
        gain_g = 0.21 + 0.96 * sun_frac
        gain_r = 0.18 + 1.18 * sun_frac
        illum_bgr = np.stack([gain_b, gain_g, gain_r], axis=-1)

        # Specular sun hotspot lobe on sunlit half (multiplicative so dark luggage stays chromatic)
        glare = 1.0 + 0.24 * np.exp(-((xx - CW * 0.64) ** 2 + (yy - CH * 0.38) ** 2) / (2.0 * 75.0 ** 2))
        harsh = bg.astype(np.float32) * illum_bgr * glare[:, :, None]
        harsh += rng.normal(0.0, 3.2, size=harsh.shape).astype(np.float32)
        photo = np.clip(harsh, 0, 255).astype(np.uint8)

        fpath = sample_dir / f"{name}.png"
        cv2.imwrite(str(fpath), photo)
        out.append(PilgrimTagGT(name, fpath, photo, tag, ocr_meta, offsets))

    return out


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 850) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
