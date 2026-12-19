"""Entry point for Hajj-Umrah Crowd Density Estimator (Catalog #17)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import (
    ClassicalEdgeTextureProxy,
    analyze_surge_sequence,
    predict_density_cnn,
    render_annotated_hud_frame,
    train_density_cnn,
)
from src.utils import (
    THRESH_CAUTION,
    THRESH_OVERCROWDED,
    generate_crowd_dataset,
    generate_surging_video_sequence,
    save_animated_gif,
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample_input"


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Generating elevated-view plaza crowd dataset & 24-frame surge sequence...")
    tr_bgr, x_tr, y_tr, va_bgr, x_va, y_va = generate_crowd_dataset(n_train=120, n_val=36, seed=42)
    tr_counts = y_tr.sum(axis=(1, 2, 3))
    va_counts = y_va.sum(axis=(1, 2, 3))

    seq_bgr, seq_x, seq_gt_dmaps, seq_gt_counts = generate_surging_video_sequence(n_frames=24, seed=303)
    for idx in [0, 8, 14, 20]:
        cv2.imwrite(str(SAMPLE_DIR / f"plaza_surge_frame_{idx:02d}.png"), seq_bgr[idx])

    print("[2/4] Fitting Classical Edge/Texture Density Proxy...")
    classical = ClassicalEdgeTextureProxy()
    classical.fit(tr_bgr, tr_counts)
    va_pred_cls, _ = classical.predict(va_bgr)
    cls_mae = float(np.mean(np.abs(va_pred_cls - va_counts)))
    cls_rmse = float(np.sqrt(np.mean((va_pred_cls - va_counts) ** 2)))

    print("[3/4] Training PyTorch Dilated CSRNet-Lite 2D Density Regressor...")
    cnn_model, loss_hist = train_density_cnn(x_tr, y_tr, epochs=26, batch_size=24, lr=3.5e-3, seed=42)
    va_pred_cnn, va_dmaps_cnn = predict_density_cnn(cnn_model, x_va)
    cnn_mae = float(np.mean(np.abs(va_pred_cnn - va_counts)))
    cnn_rmse = float(np.sqrt(np.mean((va_pred_cnn - va_counts) ** 2)))

    torch_path = ASSETS_DIR / "csrnet_lite_crowd.pt"
    import torch
    torch.save(cnn_model.state_dict(), torch_path)

    print("[4/4] Evaluating 24-frame crowd surge video & rate-of-increase (dN/dt) early alert...")
    seq_cls_cnt, _ = classical.predict(seq_bgr)
    seq_cnn_cnt, seq_cnn_dmaps = predict_density_cnn(cnn_model, seq_x)
    surge = analyze_surge_sequence(seq_gt_counts, seq_cnn_cnt, seq_cls_cnt)

    seq_mae_cls = float(np.mean(np.abs(seq_cls_cnt - surge.gt_counts)))
    seq_mae_cnn = float(np.mean(np.abs(seq_cnn_cnt - surge.gt_counts)))

    hud_frames = [
        render_annotated_hud_frame(
            seq_bgr[t],
            seq_cnn_dmaps[t],
            t,
            seq_gt_counts[t],
            float(seq_cnn_cnt[t]),
            float(surge.rate_dndt[t]),
            surge.states[t],
            surge.surge_flags[t],
        )
        for t in range(len(seq_bgr))
    ]
    save_animated_gif(hud_frames, ASSETS_DIR / "demo.gif", duration_ms=220)

    # Multi-panel summary figure
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=140)
    peak_t = 18
    axes[0, 0].imshow(cv2.cvtColor(seq_bgr[peak_t], cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"Peak Corridor Frame (t={surge.times_sec[peak_t]:.1f}s, GT={seq_gt_counts[peak_t]} pilgrims)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(hud_frames[peak_t][:, 328:], cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"Dilated CNN Density Heatmap (Pred={seq_cnn_cnt[peak_t]:.1f})")
    axes[0, 1].axis("off")

    ax_c = axes[1, 0]
    ax_c.plot(surge.times_sec, surge.gt_counts, "k--", lw=2.0, label="Ground Truth Headcount")
    ax_c.plot(surge.times_sec, surge.classical_counts, "o-", color="#d97706", ms=3.5, alpha=0.8, label=f"Classical Edge Proxy (MAE {seq_mae_cls:.1f})")
    ax_c.plot(surge.times_sec, surge.cnn_counts, "s-", color="#2563eb", ms=4.0, lw=1.8, label=f"Dilated CSRNet-Lite (MAE {seq_mae_cnn:.1f})")
    ax_c.axhline(THRESH_CAUTION, color="#eab308", ls=":", lw=1.3, label="Caution (75)")
    ax_c.axhline(THRESH_OVERCROWDED, color="#dc2626", ls=":", lw=1.5, label="Overcrowded (130)")
    if surge.first_surge_frame is not None:
        ax_c.axvline(surge.times_sec[surge.first_surge_frame], color="#f97316", ls="-.", lw=1.6, label="Early Surge Trigger")
    ax_c.set_xlabel("Surveillance Time (s)")
    ax_c.set_ylabel("Pilgrim Count")
    ax_c.set_title("Temporal Crowd Count & Safety Thresholds")
    ax_c.legend(fontsize=7.5, loc="upper left")
    ax_c.grid(alpha=0.28)

    ax_r = axes[1, 1]
    ax_r.plot(surge.times_sec, surge.rate_dndt, "o-", color="#ea580c", lw=1.8, label="Inflow Rate dN/dt (pilgrims/s)")
    ax_r.axhline(12.0, color="#dc2626", ls="--", lw=1.4, label="Surge Alert Threshold (+12/s)")
    if surge.first_surge_frame is not None and surge.first_overcrowded_frame is not None:
        t0 = surge.times_sec[surge.first_surge_frame]
        t1 = surge.times_sec[surge.first_overcrowded_frame]
        ax_r.axvspan(t0, t1, color="#fed7aa", alpha=0.45, label=f"Early Warning Lead ({surge.lead_time_sec:.1f}s)")
    ax_r.set_xlabel("Surveillance Time (s)")
    ax_r.set_ylabel("Rate of Change dN/dt (pilgrims/s)")
    ax_r.set_title("Stretch Goal: Rate-of-Increase Early Surge Detection")
    ax_r.legend(fontsize=8, loc="upper right")
    ax_r.grid(alpha=0.28)

    fig.suptitle("Hajj/Umrah Crowd Density Estimator — Classical Baseline vs. Dilated CNN", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "result_summary.png")
    plt.close(fig)

    print("\n=== HAJJ/UMRAH CROWD DENSITY METRICS ===")
    print(f"Validation Classical Edge/Texture Proxy -> MAE: {cls_mae:.2f} | RMSE: {cls_rmse:.2f}")
    print(f"Validation Dilated CSRNet-Lite CNN      -> MAE: {cnn_mae:.2f} | RMSE: {cnn_rmse:.2f}")
    print(f"Surge Video Sequence MAE                -> Classical: {seq_mae_cls:.2f} | CNN: {seq_mae_cnn:.2f}")
    t_surge_str = f"{surge.times_sec[surge.first_surge_frame]:.1f}s" if surge.first_surge_frame is not None else "N/A"
    t_over_str = f"{surge.times_sec[surge.first_overcrowded_frame]:.1f}s" if surge.first_overcrowded_frame is not None else "N/A"
    print(
        f"Early Surge Trigger Frame: {surge.first_surge_frame} (t={t_surge_str}) | "
        f"Overcrowded Frame: {surge.first_overcrowded_frame} (t={t_over_str}) | "
        f"Lead Time: {surge.lead_time_sec:.1f}s"
    )


if __name__ == "__main__":
    main()
