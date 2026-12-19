"""Entry point for Landmark & Campus Panorama Stitcher (CSE381 Tier 1 Project #3)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import stitch_n_unordered_views
from src.utils import generate_shuffled_landmark_views, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def _frame_card(img: np.ndarray, title: str, sub: str) -> np.ndarray:
    card = np.full((360, 760, 3), (22, 26, 32), dtype=np.uint8)
    h, w = img.shape[:2]
    sc = min(736.0 / w, 282.0 / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (760 - nw) // 2, 62 + (286 - nh) // 2
    card[y0 : y0 + nh, x0 : x0 + nw] = rs
    cv2.putText(card, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (242, 246, 250), 2, cv2.LINE_AA)
    cv2.putText(card, sub, (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 215, 255), 1, cv2.LINE_AA)
    return card


def main() -> None:
    print("[1/3] Generating 4 shuffled overlapping campus landmark views (~42% overlap + exposure drift)...")
    shuffled_views, names, gt_perm = generate_shuffled_landmark_views(SAMPLE_DIR)

    print("[2/3] Discovering automatic pairwise SIFT graph order & running 4-view multi-band blending...")
    res = stitch_n_unordered_views(shuffled_views)
    true_spatial_seq = [gt_perm[i] for i in res.recovered_order]
    ph, pw = res.blended_panorama.shape[:2]

    print("[3/3] Saving progressive stitching demo.gif & result_summary.png...")
    strip_unordered = np.hstack([cv2.resize(v, (180, 130)) for v in shuffled_views])
    gif_frames = [
        _frame_card(strip_unordered, "Step 0: 4 Unordered Input Views (Exposure Drift Present)", f"Files: {', '.join(names)}"),
    ]
    for step_idx, canv in enumerate(res.progressive_canvases, 1):
        gif_frames.append(
            _frame_card(
                canv,
                f"Step {step_idx}: Progressive Homography Warp & 2-Band Blend ({step_idx}/4 views)",
                f"Auto-Recovered Order: {res.recovered_order} -> True Spatial Views {true_spatial_seq}",
            )
        )
    gif_frames.append(
        _frame_card(
            res.blended_panorama,
            f"Final Seamless 4-View Panorama ({pw}x{ph} px)",
            f"Seam Boundary Gradient Artifact Reduced by {res.seam_gradient_reduction_pct:.1f}% vs Naive Overwrite",
        )
    )
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=850)

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), dpi=140)
    axes[0].imshow(cv2.cvtColor(strip_unordered, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Unordered Input Views (Auto-Discovered Chain: {res.recovered_order}, Center Anchor: Input #{res.anchor_index + 1})")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(res.naive_panorama, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Naive Direct Overwrite Warp (Visible Exposure & Boundary Seams)")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(res.blended_panorama, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"2-Band Laplacian + Feather Blended 4-View Panorama ({pw}x{ph} px, -{res.seam_gradient_reduction_pct:.1f}% Seam Gradient)")
    axes[2].axis("off")

    fig.suptitle("Landmark & Campus Panorama Stitcher — Automatic N-View Ordering & Multi-Band Blending", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== LANDMARK & CAMPUS PANORAMA STITCHER METRICS ===")
    print(f"Input Shuffled Ground-Truth IDs : {gt_perm}")
    print(f"Auto-Recovered Chain Indices    : {res.recovered_order} -> True Spatial Order: {true_spatial_seq} (Anchor={res.anchor_index})")
    for u, v, inl, tent in res.pairwise_inliers:
        print(f"  Pair ({u} <-> {v}) RANSAC Inliers : {inl}/{tent} ({100.0 * inl / max(1, tent):.1f}%)")
    print(f"Final Panorama Dimensions       : {pw}x{ph} px")
    print(f"Seam Artifact Gradient Reduction: {res.seam_gradient_reduction_pct:.1f}%")


if __name__ == "__main__":
    main()
