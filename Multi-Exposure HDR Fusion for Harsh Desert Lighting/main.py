"""Entry point for Multi-Exposure HDR Fusion for Harsh Desert Lighting."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import compute_clipping_percentages, compute_entropy_bits, run_hdr_pipeline
from src.utils import generate_desert_hdr_bracket, save_animated_gif

BASE_DIR = Path(__file__).resolve().parent


def _bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _make_hud_frame(
    img_bgr: np.ndarray,
    title: str,
    subtitle: str,
    accent_bgr: tuple[int, int, int] = (64, 200, 255),
) -> np.ndarray:
    """Render clean dark banner header & metric footer onto a frame for demo.gif."""
    h, w, _ = img_bgr.shape
    canvas = np.zeros((h + 74, w, 3), dtype=np.uint8)
    canvas[:44, :] = (20, 24, 32)
    canvas[44 : 44 + h, :] = img_bgr
    canvas[44 + h :, :] = (16, 19, 26)
    cv2.line(canvas, (0, 43), (w, 43), accent_bgr, 2)

    cv2.putText(
        canvas,
        title,
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (245, 248, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        subtitle,
        (14, 44 + h + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (190, 215, 240),
        1,
        cv2.LINE_AA,
    )
    return _bgr_to_rgb(canvas)


def build_demo_gif(dataset: Dict[str, object], results: Dict[str, object], out_path: Path) -> None:
    """Assemble 10-stage animated GIF walking from -2..+2 EV brackets to de-ghosted HDR."""
    ev_stops: List[int] = dataset["ev_stops"]  # type: ignore[assignment]
    images_bgr: List[np.ndarray] = dataset["images_bgr"]  # type: ignore[assignment]
    shutter_times: np.ndarray = dataset["shutter_times"]  # type: ignore[assignment]
    metrics: Dict[str, float] = results["metrics"]  # type: ignore[assignment]

    frames_rgb: List[np.ndarray] = []
    durations: List[int] = []

    descriptions = [
        "Resolves blazing solar disk & desert clouds; archway shadows crushed black",
        "Solar corona & distant pyramids visible; interior temple columns remain dark",
        "Reference exposure (0 EV): balanced dunes, blown sky & crushed hieroglyphs",
        "Archway stone blocks emerge; desert sky & courtyard begin saturating",
        "Deep shaded Egyptian hieroglyphs clearly legible; exterior scene blown white",
    ]

    for ev, dt, img, desc in zip(ev_stops, shutter_times, images_bgr, descriptions):
        _, _, clip_tot = compute_clipping_percentages(img)
        ent = compute_entropy_bits(img)
        frames_rgb.append(
            _make_hud_frame(
                img,
                f"Input Bracket: {ev:+d} EV  (dt = {dt:.4f}s)",
                f"{desc} | Entropy: {ent:.2f}b | Clipped: {clip_tot:.1f}%",
                accent_bgr=(80, 175, 255),
            )
        )
        durations.append(950)

    # Frame 6: False-color Log10 Radiance Map
    hdr_deg: np.ndarray = results["hdr_deghosted"]  # type: ignore[assignment]
    hdr_lum = 0.114 * hdr_deg[..., 0] + 0.587 * hdr_deg[..., 1] + 0.299 * hdr_deg[..., 2]
    log_lum = np.log10(np.maximum(hdr_lum, 1e-3))
    log_norm = np.clip((log_lum - (-3.0)) / 5.0 * 255.0, 0, 255).astype(np.uint8)
    rad_heatmap = cv2.applyColorMap(log_norm, cv2.COLORMAP_INFERNO)
    frames_rgb.append(
        _make_hud_frame(
            rad_heatmap,
            "Recovered Log10 Irradiance Map (100,000:1 Scene Range)",
            f"Linearized & merged across 5 brackets | Dynamic range: {metrics['recovered_stops']:.1f} stops",
            accent_bgr=(40, 140, 255),
        )
    )
    durations.append(1200)

    # Frame 7: Naive Ghosted HDR showing multiple traveler & palm frond clones
    ghosted_vis = results["ldr_ghosted"].copy()  # type: ignore[union-attr]
    cv2.rectangle(ghosted_vis, (205, 268), (368, 350), (40, 60, 255), 2)
    cv2.rectangle(ghosted_vis, (335, 38), (475, 145), (40, 60, 255), 2)
    frames_rgb.append(
        _make_hud_frame(
            ghosted_vis,
            "Naive HDR Merge (Motion Ghosts Present)",
            f"Moving traveler & swaying palm fronds leave 5 ghost trails | Motion ROI RMSE: {metrics['ghost_rmse_before']:.2f}",
            accent_bgr=(60, 70, 255),
        )
    )
    durations.append(1350)

    # Frame 8: Motion Ghost Detection Mask overlay
    ghost_mask: np.ndarray = results["ghost_mask"]  # type: ignore[assignment]
    mask_heat = cv2.applyColorMap((ghost_mask * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(images_bgr[2], 0.45, mask_heat, 0.75, 0.0)
    frames_rgb.append(
        _make_hud_frame(
            overlay,
            "Stretch Goal: Cross-Exposure Ghost Detection Mask",
            "Detects radiance inconsistencies vs 0 EV reference & zeros off-reference moving weights",
            accent_bgr=(255, 190, 50),
        )
    )
    durations.append(1300)

    # Frame 9: Final De-Ghosted Reinhard + Local Detail HDR
    frames_rgb.append(
        _make_hud_frame(
            results["ldr_deghosted"],  # type: ignore[arg-type]
            "De-Ghosted HDR (Reinhard + Bilateral Local Detail Boost)",
            f"Sun disk + shaded hieroglyphs recovered | Entropy: {metrics['entropy_hdr_bits']:.2f}b | Clipping: {metrics['total_clip_hdr_pct']:.2f}% | Ghost RMSE -{metrics['ghost_rmse_reduction_pct']:.1f}%",
            accent_bgr=(90, 235, 120),
        )
    )
    durations.append(1750)

    # Frame 10: Mertens Exposure Fusion comparison
    frames_rgb.append(
        _make_hud_frame(
            results["ldr_mertens"],  # type: ignore[arg-type]
            "Comparison: Mertens Multi-Scale Exposure Fusion",
            f"Direct contrast/saturation/well-exposedness pyramid fusion | Entropy: {metrics['entropy_mertens_bits']:.2f}b",
            accent_bgr=(200, 140, 255),
        )
    )
    durations.append(1450)

    save_animated_gif(frames_rgb, out_path, durations_ms=durations)


def build_result_summary(dataset: Dict[str, object], results: Dict[str, object], out_path: Path) -> None:
    """Render comprehensive 3-row multi-panel summary figure to assets/result_summary.png."""
    ev_stops: List[int] = dataset["ev_stops"]  # type: ignore[assignment]
    images_bgr: List[np.ndarray] = dataset["images_bgr"]  # type: ignore[assignment]
    metrics: Dict[str, float] = results["metrics"]  # type: ignore[assignment]

    plt.rcParams.update(
        {
            "figure.facecolor": "#0f131a",
            "axes.facecolor": "#161b24",
            "axes.edgecolor": "#2c3545",
            "text.color": "#e8edf5",
            "axes.labelcolor": "#cfd8e6",
            "xtick.color": "#9fb0c7",
            "ytick.color": "#9fb0c7",
        }
    )

    fig = plt.figure(figsize=(18, 12.2), dpi=150)
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.18, 1.05], hspace=0.28, wspace=0.14)

    fig.suptitle(
        "Multi-Exposure HDR Fusion & Motion De-Ghosting for Harsh Desert Lighting (100,000:1 Scene)",
        fontsize=16,
        fontweight="bold",
        color="#f5f8ff",
        y=0.975,
    )

    # Row 1: 5 Input Exposure Brackets [-2, -1, 0, +1, +2] EV
    for idx, (ev, img) in enumerate(zip(ev_stops, images_bgr)):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(_bgr_to_rgb(img))
        shd, hlt, tot = compute_clipping_percentages(img)
        ent = compute_entropy_bits(img)
        ax.set_title(
            f"Bracket {ev:+d} EV\nEntropy {ent:.2f}b | Clip {tot:.1f}%",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    # Row 2: [0..1] False-color Log10 Radiance, [1..2] Ghost Detection Mask, [2..3] Naive Ghosted HDR, [3..5] De-Ghosted Reinhard HDR
    ax_rad = fig.add_subplot(gs[1, 0])
    hdr_deg: np.ndarray = results["hdr_deghosted"]  # type: ignore[assignment]
    hdr_lum = 0.114 * hdr_deg[..., 0] + 0.587 * hdr_deg[..., 1] + 0.299 * hdr_deg[..., 2]
    im_rad = ax_rad.imshow(np.log10(np.maximum(hdr_lum, 1e-3)), cmap="inferno", vmin=-3.0, vmax=2.0)
    ax_rad.set_title("Log10 Radiance Map\n(-3.0 to +2.0 log W/sr/m²)", fontsize=10, fontweight="bold")
    ax_rad.set_xticks([])
    ax_rad.set_yticks([])
    cbar = fig.colorbar(im_rad, ax=ax_rad, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=8)

    ax_mask = fig.add_subplot(gs[1, 1])
    ax_mask.imshow(results["ghost_mask"], cmap="turbo", vmin=0.0, vmax=1.0)
    ax_mask.set_title("Motion Ghost Mask\n(vs 0 EV Reference)", fontsize=10, fontweight="bold")
    ax_mask.set_xticks([])
    ax_mask.set_yticks([])

    ax_ghost = fig.add_subplot(gs[1, 2])
    ghost_vis = results["ldr_ghosted"].copy()  # type: ignore[union-attr]
    cv2.rectangle(ghost_vis, (205, 268), (368, 350), (50, 70, 255), 3)
    cv2.rectangle(ghost_vis, (335, 38), (475, 145), (50, 70, 255), 3)
    ax_ghost.imshow(_bgr_to_rgb(ghost_vis))
    ax_ghost.set_title(
        f"Naive HDR (Ghosted)\nMotion RMSE: {metrics['ghost_rmse_before']:.2f}",
        fontsize=10,
        fontweight="bold",
        color="#ff8e8e",
    )
    ax_ghost.set_xticks([])
    ax_ghost.set_yticks([])

    ax_final = fig.add_subplot(gs[1, 3:5])
    ax_final.imshow(_bgr_to_rgb(results["ldr_deghosted"]))  # type: ignore[arg-type]
    ax_final.set_title(
        f"De-Ghosted Reinhard + Local Detail HDR  |  Entropy: {metrics['entropy_hdr_bits']:.2f} bits  |  "
        f"Clipped: {metrics['total_clip_hdr_pct']:.2f}%  |  Ghost RMSE: {metrics['ghost_rmse_after']:.2f} (-{metrics['ghost_rmse_reduction_pct']:.1f}%)",
        fontsize=10.5,
        fontweight="bold",
        color="#84f5a7",
    )
    ax_final.set_xticks([])
    ax_final.set_yticks([])

    # Row 3: [0..1] Mertens Fusion, [2] Zoom Comparison (Walker Ghosts vs De-Ghosted), [3..4] Quantitative Bar Charts
    ax_mert = fig.add_subplot(gs[2, 0:2])
    ax_mert.imshow(_bgr_to_rgb(results["ldr_mertens"]))  # type: ignore[arg-type]
    ax_mert.set_title(
        f"Mertens Exposure Fusion Comparison (Entropy: {metrics['entropy_mertens_bits']:.2f} bits)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_mert.set_xticks([])
    ax_mert.set_yticks([])

    # Side-by-side crop inset of walking figure ghost removal
    ax_crop = fig.add_subplot(gs[2, 2])
    crop_g = _bgr_to_rgb(results["ldr_ghosted"][262:356, 205:368])  # type: ignore[index]
    crop_d = _bgr_to_rgb(results["ldr_deghosted"][262:356, 205:368])  # type: ignore[index]
    divider = np.full((6, crop_g.shape[1], 3), 240, dtype=np.uint8)
    stacked_crop = np.vstack([crop_g, divider, crop_d])
    ax_crop.imshow(stacked_crop)
    ax_crop.set_title("Courtyard Motion Zoom\nTop: Ghosted | Bottom: De-Ghosted", fontsize=9.8, fontweight="bold")
    ax_crop.set_xticks([])
    ax_crop.set_yticks([])

    # Quantitative Metrics Chart
    ax_bar = fig.add_subplot(gs[2, 3:5])
    categories = [
        "Entropy (bits)\n[Higher = Richer]",
        "Shadow Clip (%)\n[Lower = Better]",
        "Highlight Clip (%)\n[Lower = Better]",
        "Ghost ROI RMSE\n[Lower = Cleaner]",
    ]
    vals_before = [
        metrics["entropy_0ev_bits"],
        metrics["shadow_clip_0ev_pct"],
        metrics["highlight_clip_0ev_pct"],
        metrics["ghost_rmse_before"],
    ]
    vals_after = [
        metrics["entropy_hdr_bits"],
        metrics["shadow_clip_hdr_pct"],
        metrics["highlight_clip_hdr_pct"],
        metrics["ghost_rmse_after"],
    ]

    x = np.arange(len(categories))
    width = 0.36
    b1 = ax_bar.bar(x - width / 2, vals_before, width, label="0 EV Single Shot / Naive Ghosted", color="#e06c75")
    b2 = ax_bar.bar(x + width / 2, vals_after, width, label="De-Ghosted Reinhard+Local HDR", color="#56d364")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(categories, fontsize=8.8)
    ax_bar.set_title("Quantitative Performance Benchmarks", fontsize=10.5, fontweight="bold")
    ax_bar.legend(loc="upper right", fontsize=8.5, framealpha=0.85)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.25)
    ax_bar.set_ylim(0, max(max(vals_before), max(vals_after)) * 1.24)

    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax_bar.annotate(
                f"{h_val:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h_val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    assets_dir = BASE_DIR / "assets"
    sample_dir = assets_dir / "sample_input"

    print("[1/4] Synthesizing 100,000:1 HDR Egyptian desert & temple archway bracket [-2..+2 EV]...")
    dataset = generate_desert_hdr_bracket(sample_dir=sample_dir)

    print("[2/4] Running HDR linearization, hat-weighted merge, ghost removal, and tone-mapping...")
    results = run_hdr_pipeline(dataset)

    gif_path = assets_dir / "demo.gif"
    summary_path = assets_dir / "result_summary.png"

    print("[3/4] Rendering animated assets/demo.gif...")
    build_demo_gif(dataset, results, gif_path)

    print("[4/4] Rendering multi-panel assets/result_summary.png...")
    build_result_summary(dataset, results, summary_path)

    m = results["metrics"]
    print("\n=== Multi-Exposure HDR Fusion Metrics ===")
    print(f"Scene Dynamic Range         : {m['scene_dynamic_range_ratio']:,.0f}:1")
    print(f"Recovered Dynamic Range     : {m['recovered_dynamic_range_ratio']:,.0f}:1 ({m['recovered_stops']:.2f} stops)")
    print(f"Luminance Entropy (0 EV)    : {m['entropy_0ev_bits']:.3f} bits")
    print(f"Luminance Entropy (HDR)     : {m['entropy_hdr_bits']:.3f} bits (Mertens: {m['entropy_mertens_bits']:.3f} bits)")
    print(
        f"Clipping (0 EV Single Shot) : {m['total_clip_0ev_pct']:.2f}% "
        f"(Shadow: {m['shadow_clip_0ev_pct']:.2f}%, Highlight: {m['highlight_clip_0ev_pct']:.2f}%)"
    )
    print(
        f"Clipping (De-Ghosted HDR)   : {m['total_clip_hdr_pct']:.2f}% "
        f"(Shadow: {m['shadow_clip_hdr_pct']:.2f}%, Highlight: {m['highlight_clip_hdr_pct']:.2f}%)"
    )
    print(
        f"Ghost Artifact ROI RMSE     : {m['ghost_rmse_before']:.2f} -> {m['ghost_rmse_after']:.2f} "
        f"({m['ghost_rmse_reduction_pct']:.2f}% reduction)"
    )


if __name__ == "__main__":
    main()
