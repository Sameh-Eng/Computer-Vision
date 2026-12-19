"""Entry point for Classical Vision Toolkit (CSE381 Milestone 1)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.pipeline import evaluate_harris_detector, run_lane_detection, run_sift_ratio_ablation
from src.utils import ensure_sample_inputs, make_banner_frame, save_animated_gif, to_rgb

BASE_DIR = Path(__file__).resolve().parent


def build_summary_figure(lane_res: dict, harris_res: dict, sift_res: dict, out_path: Path) -> np.ndarray:
    """Render high-resolution 2x3 summary figure and return its RGB buffer."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        (
            axes[0, 0],
            to_rgb(lane_res["edges_vis"]),
            f"1. Canny + Trapezoidal ROI ({lane_res['rejected_edge_pct']:.1f}% clutter rejected)",
        ),
        (
            axes[0, 1],
            to_rgb(lane_res["overlay"]),
            f"2. HoughLinesP Corridor (VP=({lane_res['vanishing_point'][0]:.1f}, {lane_res['vanishing_point'][1]:.1f}))",
        ),
        (
            axes[0, 2],
            to_rgb(harris_res["heatmap_bgr"]),
            "3. From-Scratch Harris Tensor Response R",
        ),
        (
            axes[1, 0],
            to_rgb(harris_res["compare_bgr"]),
            f"4. Scratch ({harris_res['scratch_count']}) vs OpenCV ({harris_res['opencv_count']}) | {harris_res['agreement_pct']:.1f}% Match",
        ),
        (
            axes[1, 1],
            to_rgb(sift_res["match_vis_bgr"]),
            "5. SIFT + Lowe Ratio (0.75) + RANSAC Homography",
        ),
    ]

    for ax, img, title in panels:
        ax.imshow(img)
        ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
        ax.axis("off")

    # Panel 6: Quantitative Lowe Ratio-Test Ablation chart
    ax6 = axes[1, 2]
    ax6.set_facecolor("#1e293b")
    rows = sift_res["ablation_rows"]
    x_lbls = [f"{r['ratio']:.2f}" for r in rows]
    x_pos = np.arange(len(rows))
    tentative = [r["tentative_matches"] for r in rows]
    inliers = [r["ransac_inliers"] for r in rows]
    rates = [r["inlier_rate_pct"] for r in rows]

    w = 0.36
    ax6.bar(x_pos - w / 2, tentative, width=w, color="#60a5fa", label="Ratio-Passed Matches")
    ax6.bar(x_pos + w / 2, inliers, width=w, color="#34d399", label="RANSAC Inliers")
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(x_lbls, color="#e2e8f0")
    ax6.set_xlabel("Lowe Ratio Threshold", color="#cbd5e1", fontsize=9.5)
    ax6.set_ylabel("Feature Match Count", color="#cbd5e1", fontsize=9.5)
    ax6.tick_params(axis="y", colors="#e2e8f0")
    for spine in ax6.spines.values():
        spine.set_color("#475569")

    ax6_t = ax6.twinx()
    ax6_t.plot(x_pos, rates, color="#fbbf24", marker="o", linewidth=2.2, label="Inlier Rate (%)")
    ax6_t.set_ylabel("RANSAC Inlier Rate (%)", color="#fbbf24", fontsize=9.5)
    ax6_t.set_ylim(0, 108)
    ax6_t.tick_params(axis="y", colors="#fbbf24")
    for idx, val in enumerate(rates):
        ax6_t.annotate(
            f"{val:.1f}%",
            (x_pos[idx], val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            color="#fde68a",
            fontsize=8.5,
            fontweight="bold",
        )

    ax6.set_title("6. Lowe Ratio Test vs RANSAC Inlier Rate", color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
    ax6.legend(loc="upper left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8)

    fig.suptitle(
        "Classical Vision Toolkit — Edge Geometry, Structure Tensor Corners & SIFT Homography",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=160, facecolor=fig.get_facecolor())

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    summary_rgb = rgba[:, :, :3].copy()
    plt.close(fig)
    return summary_rgb


def main() -> None:
    assets_dir = BASE_DIR / "assets"
    sample_dir = assets_dir / "sample_input"
    inputs = ensure_sample_inputs(sample_dir, seed=42)

    lane_res = run_lane_detection(inputs["highway"])
    harris_res = evaluate_harris_detector(inputs["corners"], inputs["corners_rot"], inputs["rot_mat"])
    sift_res = run_sift_ratio_ablation(inputs["sift_ref"], inputs["sift_tgt"], inputs["h_gt"])

    summary_path = assets_dir / "result_summary.png"
    summary_rgb = build_summary_figure(lane_res, harris_res, sift_res, summary_path)

    r75 = next(r for r in sift_res["ablation_rows"] if abs(r["ratio"] - 0.75) < 1e-6)
    gif_frames = [
        make_banner_frame(
            to_rgb(inputs["highway"]),
            "Step 1/6: Synthetic Multi-Lane Highway Input",
            "640x420 scene with asphalt noise, dashed/solid lanes, and non-road distractors",
        ),
        make_banner_frame(
            to_rgb(lane_res["edges_vis"]),
            "Step 2/6: Canny Edges + Trapezoidal ROI Masking",
            f"Rejected {lane_res['rejected_edge_pct']:.1f}% background edge clutter outside road corridor",
        ),
        make_banner_frame(
            to_rgb(lane_res["overlay"]),
            "Step 3/6: HoughLinesP Lane Regression & Vanishing Point",
            f"Accepted {lane_res['accepted_segments']}/{lane_res['total_segments']} segments | VP = ({lane_res['vanishing_point'][0]:.1f}, {lane_res['vanishing_point'][1]:.1f}) px",
        ),
        make_banner_frame(
            np.hstack([to_rgb(harris_res["heatmap_bgr"]), to_rgb(harris_res["compare_bgr"])]),
            "Step 4/6: From-Scratch Harris Corner Structure Tensor & NMS",
            f"Scratch: {harris_res['scratch_count']} corners | OpenCV: {harris_res['opencv_count']} | {harris_res['scratch_repeatability_pct']:.1f}% 30-deg repeatability",
        ),
        make_banner_frame(
            to_rgb(sift_res["match_vis_bgr"]),
            "Step 5/6: SIFT Feature Matching + RANSAC Homography (ratio=0.75)",
            f"{r75['ransac_inliers']}/{r75['tentative_matches']} RANSAC inliers ({r75['inlier_rate_pct']:.1f}%) | Corner error = {r75['corner_error_px']:.2f} px",
        ),
        make_banner_frame(
            summary_rgb,
            "Step 6/6: Classical Vision Toolkit — Quantitative Summary",
            "Lowe ratio ablation [0.50, 0.65, 0.75, 0.90] + scratch Harris vs OpenCV benchmark",
        ),
    ]
    gif_path = assets_dir / "demo.gif"
    save_animated_gif(gif_frames, gif_path, duration=650)

    print("=== Classical Vision Toolkit — Milestone 1 Results ===")
    print(
        f"[Lane Detector] Hough segments: {lane_res['accepted_segments']}/{lane_res['total_segments']} accepted | "
        f"Clutter rejected by ROI: {lane_res['rejected_edge_pct']:.1f}% | "
        f"Vanishing point: ({lane_res['vanishing_point'][0]:.1f}, {lane_res['vanishing_point'][1]:.1f}) px"
    )
    print(
        f"[Harris Detector] Scratch corners: {harris_res['scratch_count']} | "
        f"OpenCV corners: {harris_res['opencv_count']} | "
        f"Spatial agreement: {harris_res['agreement_pct']:.1f}% | "
        f"30-deg Repeatability -> Scratch: {harris_res['scratch_repeatability_pct']:.1f}% vs OpenCV: {harris_res['opencv_repeatability_pct']:.1f}%"
    )
    print(f"[SIFT + RANSAC] Keypoints -> Ref: {sift_res['kp_ref_count']}, Target: {sift_res['kp_tgt_count']}")
    print("Ratio | Tentative | RANSAC Inliers | Inlier Rate (%) | Homography Error (px)")
    for row in sift_res["ablation_rows"]:
        print(
            f" {row['ratio']:.2f} | {row['tentative_matches']:9d} | {row['ransac_inliers']:14d} | "
            f"{row['inlier_rate_pct']:15.1f} | {row['corner_error_px']:21.2f}"
        )
    print(f"Saved: {gif_path} ({gif_path.stat().st_size:,} bytes)")
    print(f"Saved: {summary_path} ({summary_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
