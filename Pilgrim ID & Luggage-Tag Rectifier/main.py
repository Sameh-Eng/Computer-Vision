"""Entry point for Pilgrim ID & Luggage-Tag Rectifier (CSE381 Tier 2 Project #9)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import process_pilgrim_tag
from src.utils import build_glyph_atlas, generate_pilgrim_tags, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    print("[1/3] Generating 4 harsh split-sun/shadow outdoor pilgrim ID & luggage tags...")
    tags = generate_pilgrim_tags(SAMPLE_DIR)
    atlas = build_glyph_atlas()

    print("[2/3] Running homography rectification, ISP shadow/WB/CLAHE restoration & OCR evaluation...")
    results = [process_pilgrim_tag(t, atlas) for t in tags]

    mean_corner = float(np.mean([r.corner_err_px for r in results]))
    mean_step_pre = float(np.mean([r.illumination_step_before for r in results]))
    mean_step_post = float(np.mean([r.illumination_step_after for r in results]))
    mean_ocr_pre = float(np.mean([r.ocr_acc_before_pct for r in results]))
    mean_ocr_post = float(np.mean([r.ocr_acc_after_pct for r in results]))

    print("[3/3] Exporting stage-by-stage restoration demo.gif & result_summary.png...")
    gif_frames = []
    for t, r in zip(tags, results):
        p1 = cv2.resize(t.raw_photo_bgr, (340, 220))
        p2 = cv2.resize(r.raw_rectified_bgr, (340, 220))
        p3 = cv2.resize(r.isp_restored_bgr, (340, 220))
        cv2.putText(p1, f"1. Outdoor Input ({t.name})", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 230, 255), 1)
        cv2.putText(p2, f"2. Homography Only (OCR: {r.ocr_acc_before_pct:.0f}%)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (60, 170, 255), 1)
        cv2.putText(p3, f"3. ISP WB+CLAHE (OCR: {r.ocr_acc_after_pct:.0f}%)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 220, 80), 2)
        gif_frames.append(np.hstack([p1, p2, p3]))
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=950)

    r0 = results[0]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), dpi=140)
    axes[0, 0].imshow(cv2.cvtColor(tags[0].raw_photo_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Harsh Outdoor Sun/Shadow Input (tag_01_makkah_express)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(r0.raw_rectified_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"Homography Without ISP (Shadow Step: {r0.illumination_step_before:.1f}, OCR: {r0.ocr_acc_before_pct:.1f}%)")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(cv2.cvtColor(r0.isp_restored_bgr, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f"ISP WB + Shadow Div + CLAHE (Step: {r0.illumination_step_after:.1f}, OCR: {r0.ocr_acc_after_pct:.1f}%)")
    axes[1, 0].axis("off")

    names = [f"Tag {i+1}" for i in range(len(tags))]
    x = np.arange(len(tags))
    axes[1, 1].bar(x - 0.18, [r.ocr_acc_before_pct for r in results], width=0.35, color="#dc2626", label="Before ISP (Homography Only)")
    axes[1, 1].bar(x + 0.18, [r.ocr_acc_after_pct for r in results], width=0.35, color="#16a34a", label="After ISP (WB + Shadow Div + CLAHE)")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(names)
    axes[1, 1].set_ylim(0, 112)
    axes[1, 1].set_ylabel("Character OCR Accuracy (%)")
    axes[1, 1].set_title("Stretch Goal: Character Readability Before vs. After ISP")
    axes[1, 1].legend(fontsize=8.5)

    fig.suptitle("Pilgrim ID & Luggage-Tag Rectifier — Homography + Harsh-Lighting ISP", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== PILGRIM ID & LUGGAGE-TAG RECTIFIER METRICS ===")
    for t, r in zip(tags, results):
        print(
            f"  - {t.name:<24} | Corner Err: {r.corner_err_px:.2f} px | "
            f"Shadow Step: {r.illumination_step_before:5.1f} -> {r.illumination_step_after:4.1f} | "
            f"OCR: {r.ocr_acc_before_pct:5.1f}% -> {r.ocr_acc_after_pct:5.1f}% | Read: {r.decoded_after[0]}"
        )
    print(f"Mean Corner Localization Err  : {mean_corner:.2f} px")
    print(f"Sun/Shadow Step Asymmetry     : {mean_step_pre:.1f} -> {mean_step_post:.1f} ADU")
    print(f"Character OCR Accuracy        : {mean_ocr_pre:.1f}% -> {mean_ocr_post:.1f}% (+{mean_ocr_post - mean_ocr_pre:.1f}%)")


if __name__ == "__main__":
    main()
