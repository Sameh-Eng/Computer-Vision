"""CLI runner for Build-Your-Own-ISP Demo (CSE381 Tier 2 Project #11)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import run_inspectable_isp
from src.utils import generate_bundled_raw_shots, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    print("[1/3] Generating 3 bundled 14-bit RGGB Bayer RAW shots & simulated Phone Auto-JPEG baselines...")
    bundles = generate_bundled_raw_shots(SAMPLE_DIR)

    print("[2/3] Stepping through 6-stage Malvar-He-Cutler ISP & benchmarking against Bilinear & Phone JPEG...")
    all_res = [run_inspectable_isp(b.raw_14bit, b.gt_srgb_bgr, b.phone_jpeg_bgr) for b in bundles]

    print("[3/3] Rendering interactive slider-style stage walkthrough demo.gif & result_summary.png...")
    b0, r0 = bundles[0], all_res[0]
    gif_frames = []
    stage_items = list(r0.stages_bgr.items())
    for idx, (st_name, img_bgr) in enumerate(stage_items, 1):
        card = np.full((390, 760, 3), (22, 25, 32), dtype=np.uint8)
        left = cv2.resize(img_bgr, (356, 240))
        right = cv2.resize(b0.phone_jpeg_bgr, (356, 240))
        card[68:308, 16:372] = left
        card[68:308, 388:744] = right
        cv2.putText(card, f"ISP Slider [{idx}/6] -> {st_name}", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (110, 225, 255), 2, cv2.LINE_AA)
        cv2.putText(card, "Phone Auto-JPEG (Oversharpened + S-Curve)", (388, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 190, 205), 1, cv2.LINE_AA)
        cv2.putText(card, "Your Modular RAW ISP Output", (16, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 240, 140), 1, cv2.LINE_AA)
        # Visual slider progress bar at bottom
        cv2.rectangle(card, (40, 336), (720, 352), (55, 62, 72), -1)
        prog_x = int(40 + (680 * idx / 6.0))
        cv2.rectangle(card, (40, 336), (prog_x, 352), (65, 195, 250), -1)
        cv2.putText(
            card,
            f"Final ISP PSNR: {r0.psnr_malvar_db:.2f} dB (Delta-E {r0.delta_e_isp:.2f}) vs Phone JPEG: {r0.psnr_phone_jpeg_db:.2f} dB (Delta-E {r0.delta_e_phone:.2f})",
            (40, 376),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (225, 230, 238),
            1,
            cv2.LINE_AA,
        )
        gif_frames.append(card)
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=900)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), dpi=140)
    for ax, (st_name, img_bgr) in zip(axes.ravel(), stage_items):
        ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        ax.set_title(st_name, fontsize=10)
        ax.axis("off")
    fig.suptitle(
        f"Build-Your-Own-ISP Demo — Malvar PSNR: {r0.psnr_malvar_db:.2f} dB vs Bilinear: {r0.psnr_bilinear_db:.2f} dB vs Phone JPEG: {r0.psnr_phone_jpeg_db:.2f} dB",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== BUILD-YOUR-OWN-ISP DEMO METRICS ===")
    for b, r in zip(bundles, all_res):
        print(
            f"  - {b.name:<32} | Malvar PSNR: {r.psnr_malvar_db:5.2f} dB (Bilinear: {r.psnr_bilinear_db:5.2f} dB) | "
            f"Phone JPEG: {r.psnr_phone_jpeg_db:5.2f} dB | Delta-E ISP vs Phone: {r.delta_e_isp:.2f} vs {r.delta_e_phone:.2f}"
        )


if __name__ == "__main__":
    main()
