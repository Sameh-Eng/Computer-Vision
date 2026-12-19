"""Entry point for Deep Vision - CNN + Transfer Learning (CSE381 Milestone 3: Labs 10-11)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from src.pipeline import run_deep_vision_suite
from src.utils import FLOWER_CLASSES, generate_pretext_and_target_datasets, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    print("[1/3] Generating 6-class flower recognition dataset + auxiliary pretext dataset...")
    x_pre, y_pre, x_tr, y_tr, x_te, y_te, _ = generate_pretext_and_target_datasets(SAMPLE_DIR)

    print("[2/3] Training MLP Baseline, Scratch CNN, and Transfer-Learned CNN...")
    res = run_deep_vision_suite(x_pre, y_pre, x_tr, y_tr, x_te, y_te)
    torch.save(res.transfer_model.state_dict(), ASSETS_DIR / "transfer_cnn.pt")

    print("[3/3] Building inference gallery demo.gif & result_summary.png...")
    gif_frames = []
    for cls_i, cname in enumerate(FLOWER_CLASSES):
        idx = int(np.where(y_te == cls_i)[0][0])
        rgb = (x_te[idx].transpose(1, 2, 0) * 255.0).astype(np.uint8)
        bgr_big = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (240, 240), interpolation=cv2.INTER_NEAREST)
        probs = res.transfer_probs[idx]
        pred_c = int(np.argmax(probs))

        card = np.full((300, 640, 3), (24, 28, 36), dtype=np.uint8)
        card[44:284, 20:260] = bgr_big
        cv2.putText(card, f"Transfer-Learned CNN Inference | True: {cname}", (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 245, 250), 2, cv2.LINE_AA)
        for k, fname in enumerate(FLOWER_CLASSES):
            y_bar = 65 + k * 36
            p = float(probs[k])
            bar_w = int(round(210 * p))
            col = (70, 215, 95) if k == pred_c else (85, 115, 160)
            cv2.putText(card, f"{fname[:14]:<14}", (280, y_bar + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 226, 234), 1, cv2.LINE_AA)
            cv2.rectangle(card, (405, y_bar), (405 + bar_w, y_bar + 18), col, -1)
            cv2.putText(card, f"{p * 100:5.1f}%", (568, y_bar + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 244, 248), 1, cv2.LINE_AA)
        gif_frames.append(card)
    save_animated_gif(gif_frames, ASSETS_DIR / "demo.gif", duration_ms=850)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=140)
    ep = np.arange(1, len(res.mlp_curve) + 1)
    axes[0].plot(ep, res.mlp_curve, "o--", color="#64748b", ms=3.5, label=f"MLP Baseline ({res.mlp_acc:.1f}%)")
    axes[0].plot(ep, res.scratch_curve, "s-", color="#d97706", ms=3.5, label=f"Scratch CNN ({res.scratch_cnn_acc:.1f}%)")
    axes[0].plot(ep, res.transfer_curve, "^-", color="#16a34a", lw=2.0, ms=4.5, label=f"Transfer CNN ({res.transfer_cnn_acc:.1f}%)")
    axes[0].set_xlabel("Training Epoch")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_title("Convergence: MLP vs. Scratch CNN vs. Transfer Learning")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    names_m = ["MLP Baseline", "Scratch CNN", "Transfer CNN"]
    accs = [res.mlp_acc, res.scratch_cnn_acc, res.transfer_cnn_acc]
    bars = axes[1].bar(names_m, accs, color=["#64748b", "#d97706", "#16a34a"])
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_title(f"Transfer Gain: +{res.transfer_cnn_acc - res.mlp_acc:.1f}% vs MLP")
    for b, v in zip(bars, accs):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold")

    cm = confusion_matrix(y_te, res.transfer_probs.argmax(axis=1))
    axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks(range(6))
    axes[2].set_xticklabels([c[:6] for c in FLOWER_CLASSES], rotation=30, fontsize=8)
    axes[2].set_yticks(range(6))
    axes[2].set_yticklabels([c[:8] for c in FLOWER_CLASSES], fontsize=8)
    axes[2].set_title("Transfer CNN Confusion Matrix")
    for r in range(6):
        for c in range(6):
            axes[2].text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=8, color="white" if cm[r, c] > 18 else "black")

    fig.suptitle("Deep Vision: CNN + Transfer Learning (Milestone 3)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== DEEP VISION - CNN + TRANSFER LEARNING METRICS ===")
    print(f"MLP Baseline Test Accuracy         : {res.mlp_acc:.2f}%")
    print(f"CNN From Scratch Test Accuracy     : {res.scratch_cnn_acc:.2f}%")
    print(f"Transfer-Learned CNN Test Accuracy : {res.transfer_cnn_acc:.2f}% (+{res.transfer_cnn_acc - res.mlp_acc:.2f}% vs MLP, +{res.transfer_cnn_acc - res.scratch_cnn_acc:.2f}% vs Scratch)")
    print(f"Frozen Backbone / Trainable Params : {res.frozen_params:,} / {res.trainable_params:,}")


if __name__ == "__main__":
    main()
