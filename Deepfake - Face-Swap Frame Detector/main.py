"""Entry point for Deepfake - Face-Swap Frame Detector (CSE381 Tier 3 Project #15)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.pipeline import compute_gradcam_and_occlusion, evaluate_video_clips, train_forensic_cnn
from src.utils import generate_deepfake_video_dataset, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def _overlay_heat(crop_chw: np.ndarray, heat: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor((crop_chw.transpose(1, 2, 0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cmap = cv2.applyColorMap((heat * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 0.50, cmap, 0.50, 0)


def main() -> None:
    print("[1/3] Generating multi-frame Real vs. Face-Swap portrait video clips...")
    x_tr, y_tr, test_clips = generate_deepfake_video_dataset(SAMPLE_DIR)

    print("[2/3] Training Dual-Cue Spatial+SRM ForensicFaceCNN & evaluating Frame vs. Video Majority Vote...")
    model = train_forensic_cnn(x_tr, y_tr, epochs=16)
    torch.save(model.state_dict(), ASSETS_DIR / "forensic_face_cnn.pt")
    ev = evaluate_video_clips(model, test_clips)

    print("[3/3] Computing Grad-CAM & Week-12 Occlusion Saliency maps -> demo.gif & result_summary.png...")
    gif_frames = []
    for clip, c_prob in zip(test_clips[:8], ev.clip_probs[:8]):
        crop0 = clip.crops_chw[0]
        cam, occ = compute_gradcam_and_occlusion(model, crop0)
        raw_vis = cv2.resize(cv2.cvtColor((crop0.transpose(1, 2, 0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR), (170, 170))
        cam_vis = cv2.resize(_overlay_heat(crop0, cam), (170, 170))
        occ_vis = cv2.resize(_overlay_heat(crop0, occ), (170, 170))

        card = np.full((265, 580, 3), (22, 26, 34), dtype=np.uint8)
        card[65:235, 18:188] = raw_vis
        card[65:235, 205:375] = cam_vis
        card[65:235, 392:562] = occ_vis
        gt_str = "MANIPULATED FACE-SWAP" if clip.is_fake else "AUTHENTIC REAL"
        pred_fake = c_prob >= 0.5
        col = (60, 75, 245) if pred_fake else (70, 215, 95)
        cv2.putText(card, f"{clip.clip_id} | GT: {gt_str}", (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 244, 248), 2, cv2.LINE_AA)
        cv2.putText(card, f"Video Majority Vote Fake Score: {c_prob * 100:.1f}%", (18, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        cv2.putText(card, "Face Crop", (55, 254), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 208, 218), 1)
        cv2.putText(card, "Grad-CAM Map", (238, 254), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 220, 255), 1)
        cv2.putText(card, "Occlusion Map", (425, 254), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 220, 255), 1)
        gif_frames.append(card)
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=900)

    fake_clip = next(c for c in test_clips if c.is_fake == 1)
    cam_f, occ_f = compute_gradcam_and_occlusion(model, fake_clip.crops_chw[0])
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), dpi=140)
    axes[0].imshow((fake_clip.crops_chw[0].transpose(1, 2, 0) * 255.0).astype(np.uint8))
    axes[0].set_title("Face-Swap Input Crop")
    axes[0].axis("off")

    axes[1].imshow(fake_clip.gt_seam_mask_64, cmap="magma")
    axes[1].set_title("True Inner-Face Splice Mask")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(_overlay_heat(fake_clip.crops_chw[0], cam_f), cv2.COLOR_BGR2RGB))
    axes[2].set_title("Stretch Goal: Grad-CAM Saliency")
    axes[2].axis("off")

    axes[3].imshow(cv2.cvtColor(_overlay_heat(fake_clip.crops_chw[0], occ_f), cv2.COLOR_BGR2RGB))
    axes[3].set_title("Week-12 Occlusion Sensitivity")
    axes[3].axis("off")

    fig.suptitle(
        f"Deepfake / Face-Swap Detector — Frame Acc: {ev.frame_acc_pct:.1f}% (AUC {ev.frame_auc:.3f}) -> Video Majority Vote: {ev.video_majority_acc_pct:.1f}%",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== DEEPFAKE / FACE-SWAP FRAME DETECTOR METRICS ===")
    print(f"Frame-Level Accuracy (112 test frames) : {ev.frame_acc_pct:.2f}% | ROC-AUC: {ev.frame_auc:.4f}")
    print(f"Video-Level Majority-Vote Accuracy     : {ev.video_majority_acc_pct:.2f}% ({len(test_clips)} test clips)")


if __name__ == "__main__":
    main()
