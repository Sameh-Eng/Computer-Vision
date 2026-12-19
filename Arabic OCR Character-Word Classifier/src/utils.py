"""Arabic character glyph & Right-to-Left multi-character word strip generator using Windows Tahoma/Arial fonts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 12 distinct Arabic characters (with diacritic dots & distinct stroke topologies)
ARABIC_CHARS: List[Tuple[str, str]] = [
    ("أ", "Alif"),
    ("ب", "Ba"),
    ("ت", "Ta"),
    ("ج", "Jeem"),
    ("ح", "Ha"),
    ("د", "Dal"),
    ("ر", "Ra"),
    ("س", "Seen"),
    ("ش", "Sheen"),
    ("ص", "Sad"),
    ("ع", "Ayn"),
    ("م", "Meem"),
]

# Meaningful Arabic words formed from our 12-character alphabet (spaced slightly for clean classical CC segmentation,
# reproducing archival printed/stamped textbook headings & form fields; ordered Right-to-Left!)
ARABIC_WORDS: List[Tuple[List[int], str, str]] = [
    ([11, 7, 6], "م س ر", "Masr_Root"),
    ([1, 4, 6], "ب ح ر", "Bahr_Sea"),
    ([5, 6, 7], "د ر س", "Dars_Lesson"),
    ([4, 6, 11], "ح ر م", "Haram_Sanctuary"),
    ([8, 11, 7], "ش م س", "Shams_Sun"),
    ([0, 4, 11, 5], "أ ح م د", "Ahmad_Name"),
    ([7, 4, 0, 1], "س ح أ ب", "Sahab_Cloud"),
    ([9, 1, 6], "ص ب ر", "Sabr_Patience"),
    ([10, 6, 1], "ع ر ب", "Arab"),
    ([2, 11, 6], "ت م ر", "Tamr_Dates"),
    ([3, 7, 6], "ج س ر", "Jisr_Bridge"),
    ([6, 7, 11], "ر س م", "Rasm_Drawing"),
]


def _load_arabic_font(size: int = 34) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in ("C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def render_single_arabic_glyph(char_str: str, rng: np.random.Generator, out_size: int = 32) -> np.ndarray:
    """Render a 32x32 grayscale handwritten/printed-variation Arabic character (white ink on black after norm, or paper)."""
    fsize = int(rng.integers(28, 36))
    font = _load_arabic_font(fsize)
    pil_img = Image.new("L", (56, 56), color=242)
    draw = ImageDraw.Draw(pil_img)
    bbox = draw.textbbox((0, 0), char_str, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox = (56 - tw) // 2 - bbox[0] + int(rng.integers(-2, 3))
    oy = (56 - th) // 2 - bbox[1] + int(rng.integers(-2, 3))
    ink = int(rng.integers(15, 58))
    draw.text((ox, oy), char_str, fill=ink, font=font)

    arr = np.array(pil_img, dtype=np.uint8)
    # Mild rotation & morphological stroke-thickness variation (simulates pen nib / scan variance)
    ang = float(rng.uniform(-9.5, 9.5))
    M = cv2.getRotationMatrix2D((28.0, 28.0), ang, float(rng.uniform(0.92, 1.08)))
    arr = cv2.warpAffine(arr, M, (56, 56), borderValue=242)

    # Tight crop around ink + pad to square -> 32x32 normalized tensor (same preprocessing used by word segmenter!)
    _, bw = cv2.threshold(arr, 180, 255, cv2.THRESH_BINARY_INV)
    ys, xs = np.where(bw > 0)
    if len(xs) > 4:
        x0, x1 = max(0, int(xs.min()) - 3), min(56, int(xs.max()) + 4)
        y0, y1 = max(0, int(ys.min()) - 3), min(56, int(ys.max()) + 4)
        crop = bw[y0:y1, x0:x1]
    else:
        crop = bw
    norm = normalize_char_crop(crop, out_size=out_size)
    return norm


def normalize_char_crop(bw_crop: np.ndarray, out_size: int = 32) -> np.ndarray:
    """Aspect-preserving center-padded resize of binary ink mask (incl. diacritic dots!) to (out_size, out_size)."""
    h, w = bw_crop.shape[:2]
    scale = (out_size - 6) / float(max(h, w, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    rs = cv2.resize(bw_crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((out_size, out_size), dtype=np.uint8)
    x0 = (out_size - nw) // 2
    y0 = (out_size - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = rs
    return canvas


@dataclass
class WordStripSample:
    name: str
    gt_char_indices: List[int]  # Ordered Right-to-Left!
    roman_label: str
    paper_bgr: np.ndarray


def generate_arabic_datasets(
    sample_dir: Path, seed: int = 140
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[WordStripSample]]:
    """Generate character train/test splits (12 classes) + 24 aged-paper Right-to-Left Arabic word strips."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)

    x_tr, y_tr, x_te, y_te = [], [], [], []
    for c_idx, (ch, _) in enumerate(ARABIC_CHARS):
        for _ in range(75):
            g = render_single_arabic_glyph(ch, rng)
            x_tr.append((g.astype(np.float32) / 255.0)[None, :, :])
            y_tr.append(c_idx)
        for _ in range(25):
            g = render_single_arabic_glyph(ch, rng)
            x_te.append((g.astype(np.float32) / 255.0)[None, :, :])
            y_te.append(c_idx)

    # Generate 24 archival-paper multi-character Arabic word strips (2 degraded variants per word!)
    word_samples: List[WordStripSample] = []
    font_w = _load_arabic_font(36)
    for variant in range(2):
        for w_idx, (char_ids, _, roman) in enumerate(ARABIC_WORDS):
            W_s, H_s = 340, 96
            pil_s = Image.new("RGB", (W_s, H_s), color=(238, 232, 218))  # warm aged archival parchment
            draw = ImageDraw.Draw(pil_s)

            # Place characters strictly Right-to-Left with realistic slight baseline jitter
            cursor_x = W_s - 48
            for cid in char_ids:
                ch_str = ARABIC_CHARS[cid][0]
                bbox = draw.textbbox((0, 0), ch_str, font=font_w)
                cw = bbox[2] - bbox[0]
                jy = int(rng.integers(-3, 4))
                draw.text((cursor_x - cw, 22 + jy), ch_str, fill=(28, 30, 36), font=font_w)
                cursor_x -= (cw + int(rng.integers(20, 27)))

            bgr = cv2.cvtColor(np.array(pil_s, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            # Uneven scanner shading + paper grain speckle
            grad = np.linspace(0.86, 1.04, W_s, dtype=np.float32)[None, :, None]
            bgr = np.clip(bgr.astype(np.float32) * grad + rng.normal(0, 5.5, bgr.shape), 0, 255).astype(np.uint8)

            sname = f"word_{variant * len(ARABIC_WORDS) + w_idx + 1:02d}_{roman}"
            if variant == 0 and w_idx < 4:
                cv2.imwrite(str(sample_dir / f"{sname}.png"), bgr)
            word_samples.append(WordStripSample(sname, char_ids, roman, bgr))

    return (
        np.stack(x_tr),
        np.array(y_tr, dtype=np.int64),
        np.stack(x_te),
        np.array(y_te, dtype=np.int64),
        word_samples,
    )


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 850) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
