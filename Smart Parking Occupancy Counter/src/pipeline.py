"""Perspective bay ROI calibration, hybrid MOG2 + edge/HSV detector, temporal hysteresis, and dashboards."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class BayROI:
    """Calibrated perspective polygon and interior mask for a single parking bay."""

    bay_id: str
    row: str
    cam_poly: np.ndarray        # (4, 2) int32 full bay polygon in camera image
    core_mask: np.ndarray       # uint8 binary mask of inner bay region (excludes painted lines)
    full_mask: np.ndarray       # uint8 binary mask of full bay polygon
    centroid: Tuple[int, int]


def calibrate_bay_rois(calibration: Dict[str, Any]) -> Tuple[np.ndarray, List[BayROI]]:
    """Estimate planar homography H and project metric bay polygons into angled camera ROIs."""
    world_pts = np.array(calibration["world_corners"], dtype=np.float32)
    cam_pts = np.array(calibration["camera_corners"], dtype=np.float32)
    H, _ = cv2.findHomography(world_pts, cam_pts)

    cam_w, cam_h = calibration["camera_size"]
    rois: List[BayROI] = []

    for bay in calibration["bays"]:
        w_poly = np.array(bay["world_poly"], dtype=np.float32)
        x0, y0 = w_poly[0]
        x1, y1 = w_poly[2]

        # Project full bay boundary
        pts_full = cv2.perspectiveTransform(w_poly.reshape(-1, 1, 2), H).reshape(-1, 2)
        cam_poly = np.round(pts_full).astype(np.int32)

        full_mask = np.zeros((cam_h, cam_w), dtype=np.uint8)
        cv2.fillPoly(full_mask, [cam_poly], 255)

        # Inner core polygon insets away from painted white divider lines,
        # while extending slightly toward the aisle mouth to capture bay-entry activity
        if bay["row"] == "North":
            core_world = np.array(
                [[x0 + 16.0, y0 + 34.0], [x1 - 16.0, y0 + 34.0], [x1 - 16.0, y1 + 14.0], [x0 + 16.0, y1 + 14.0]],
                dtype=np.float32,
            )
        else:
            core_world = np.array(
                [[x0 + 16.0, y0 - 14.0], [x1 - 16.0, y0 - 14.0], [x1 - 16.0, y1 - 34.0], [x0 + 16.0, y1 - 34.0]],
                dtype=np.float32,
            )
        pts_core = cv2.perspectiveTransform(core_world.reshape(-1, 1, 2), H).reshape(-1, 2)
        core_mask = np.zeros((cam_h, cam_w), dtype=np.uint8)
        cv2.fillPoly(core_mask, [np.round(pts_core).astype(np.int32)], 255)

        cx = int(round(float(np.mean(pts_full[:, 0]))))
        cy = int(round(float(np.mean(pts_full[:, 1]))))
        rois.append(
            BayROI(
                bay_id=bay["id"],
                row=bay["row"],
                cam_poly=cam_poly,
                core_mask=core_mask,
                full_mask=full_mask,
                centroid=(cx, cy),
            )
        )

    return H, rois


def _compute_structural_maps(frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute blurred grayscale, Sobel gradient magnitude, and Canny structural edges."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(gx, gy)
    canny = cv2.Canny(smooth, 55, 130)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    return sobel_mag, canny, hsv


def count_flickers(pred_matrix: np.ndarray, gt_matrix: np.ndarray) -> int:
    """Count false state transitions (spurious 1-2 frame toggles not matching GT state changes)."""
    n_frames, n_bays = pred_matrix.shape
    false_transitions = 0
    for b in range(n_bays):
        for t in range(1, n_frames):
            pred_changed = pred_matrix[t, b] != pred_matrix[t - 1, b]
            # Allow 1-frame lag around true arrival/departure transitions
            gt_window_changed = False
            for tau in range(max(1, t - 1), min(n_frames, t + 1)):
                if gt_matrix[tau, b] != gt_matrix[tau - 1, b]:
                    gt_window_changed = True
            if pred_changed and not gt_window_changed:
                false_transitions += 1
    return false_transitions


class SmartParkingPipeline:
    """Hybrid MOG2 + Canny/Sobel edge density + HSV variance occupancy monitor with temporal hysteresis."""

    def __init__(self, calibration: Dict[str, Any], empty_reference_bgr: np.ndarray) -> None:
        self.calibration = calibration
        self.homography, self.rois = calibrate_bay_rois(calibration)
        self.empty_ref = empty_reference_bgr.copy()
        self.ref_sobel, self.ref_canny, self.ref_hsv = _compute_structural_maps(self.empty_ref)

        # MOG2 background subtractor with shadow value=127 detection
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=18,
            varThreshold=30.0,
            detectShadows=True,
        )
        # Warm up MOG2 on the calibrated empty lot so frame-0 parked cars trigger foreground
        for _ in range(8):
            self.mog2.apply(self.empty_ref, learningRate=0.25)

    def run_sequence(self, frames: List[np.ndarray], gt: np.ndarray) -> Dict[str, Any]:
        """Process time-lapse frames, returning MOG2-only, raw hybrid, and smoothed hybrid predictions."""
        n_frames = len(frames)
        n_bays = len(self.rois)

        mog2_only_pred = np.zeros((n_frames, n_bays), dtype=np.int32)
        raw_hybrid_pred = np.zeros((n_frames, n_bays), dtype=np.int32)
        smooth_pred = np.zeros((n_frames, n_bays), dtype=np.int32)
        hybrid_scores = np.zeros((n_frames, n_bays), dtype=np.float32)
        ema_scores = np.zeros((n_frames, n_bays), dtype=np.float32)

        edge_scores_log = np.zeros((n_frames, n_bays), dtype=np.float32)
        hsv_scores_log = np.zeros((n_frames, n_bays), dtype=np.float32)
        mog_scores_log = np.zeros((n_frames, n_bays), dtype=np.float32)

        mog2_masks: List[np.ndarray] = []
        canny_maps: List[np.ndarray] = []

        morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        for t, frame in enumerate(frames):
            # 1. MOG2 foreground mask (discard shadow pixels labeled 127)
            fg_raw = self.mog2.apply(frame, learningRate=0.06)
            fg_clean = np.where(fg_raw == 255, 255, 0).astype(np.uint8)
            fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, morph_kernel)
            fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, morph_kernel)
            mog2_masks.append(fg_clean)

            # 2. Canny/Sobel structural gradients + HSV statistics
            sobel_mag, canny, hsv = _compute_structural_maps(frame)
            canny_maps.append(canny)

            # Reference-cancelled gradient energy (removes static painted bay numbers)
            sobel_delta = np.maximum(0.0, sobel_mag - self.ref_sobel)

            for b, roi in enumerate(self.rois):
                mask_bool = roi.core_mask > 0
                area = float(np.count_nonzero(mask_bool))

                # Feature A: MOG2 foreground ratio
                mog_ratio = float(np.count_nonzero(fg_clean[mask_bool])) / max(1.0, area)
                mog_norm = float(np.clip(mog_ratio / 0.28, 0.0, 1.0))

                # Feature B: Canny edge density + reference-subtracted Sobel gradient energy
                canny_density = float(np.count_nonzero(canny[mask_bool])) / max(1.0, area)
                ref_canny_density = float(np.count_nonzero(self.ref_canny[mask_bool])) / max(1.0, area)
                net_canny = max(0.0, canny_density - 0.85 * ref_canny_density)
                mean_sobel_delta = float(np.mean(sobel_delta[mask_bool]))
                edge_norm = float(np.clip(0.55 * (net_canny / 0.075) + 0.45 * (mean_sobel_delta / 18.0), 0.0, 1.25))

                # Feature C: HSV chromatic + intensity variance inside bay (shadow-resilient)
                bay_hsv = hsv[mask_bool]
                ref_bay_hsv = self.ref_hsv[mask_bool]
                v_std = float(np.std(bay_hsv[:, 2]))
                s_mean_delta = abs(float(np.mean(bay_hsv[:, 1])) - float(np.mean(ref_bay_hsv[:, 1])))
                # Shadow darkens V uniformly (low V std), whereas a car introduces multi-surface V std + S shift
                hsv_norm = float(np.clip(0.65 * ((v_std - 8.5) / 22.0) + 0.35 * (s_mean_delta / 38.0), 0.0, 1.25))

                edge_scores_log[t, b] = edge_norm
                hsv_scores_log[t, b] = hsv_norm
                mog_scores_log[t, b] = mog_norm

                # Baseline: MOG2-only classifier (fades out on long-parked stationary vehicles!)
                mog2_only_pred[t, b] = 1 if mog_ratio >= 0.14 else 0

                # Hybrid static + dynamic score: stationary cars stay strongly detected via edge + HSV
                score = 0.52 * edge_norm + 0.30 * hsv_norm + 0.18 * mog_norm
                hybrid_scores[t, b] = score
                raw_hybrid_pred[t, b] = 1 if score >= 0.43 else 0

                # Stage 3: Temporal EMA + Dual-Threshold Hysteresis (Schmitt Trigger)
                if t == 0:
                    # Initialize from static structural cues on frame 0
                    init_static = 0.64 * edge_norm + 0.36 * hsv_norm
                    ema_scores[t, b] = init_static
                    smooth_pred[t, b] = 1 if init_static >= 0.45 else 0
                else:
                    alpha = 0.52
                    ema_scores[t, b] = alpha * score + (1.0 - alpha) * ema_scores[t - 1, b]
                    prev_state = smooth_pred[t - 1, b]
                    # Hysteresis band [0.38, 0.52] + 2-frame transient spike immunity
                    if prev_state == 0:
                        enter_ready = ema_scores[t, b] >= 0.50 and raw_hybrid_pred[t - 1, b] == 1
                        fast_confirm = ema_scores[t, b] >= 0.58 and edge_norm >= 0.62 and mog_norm < 0.92
                        smooth_pred[t, b] = 1 if (enter_ready or fast_confirm) else 0
                    else:
                        exit_ready = ema_scores[t, b] <= 0.37 and raw_hybrid_pred[t, b] == 0
                        smooth_pred[t, b] = 0 if exit_ready else 1

        # Render annotated HUD frames
        annotated_frames: List[np.ndarray] = []
        for t in range(n_frames):
            annotated_frames.append(
                self.render_hud_frame(
                    frames[t],
                    smooth_pred[t],
                    ema_scores[t],
                    mog2_masks[t],
                    canny_maps[t],
                    frame_idx=t,
                    total_frames=n_frames,
                )
            )

        total_obs = float(n_frames * n_bays)
        mog2_acc = float(np.sum(mog2_only_pred == gt)) / total_obs * 100.0
        raw_acc = float(np.sum(raw_hybrid_pred == gt)) / total_obs * 100.0
        smooth_acc = float(np.sum(smooth_pred == gt)) / total_obs * 100.0

        raw_flickers = count_flickers(raw_hybrid_pred, gt)
        smooth_flickers = count_flickers(smooth_pred, gt)
        flicker_reduction = (
            ((raw_flickers - smooth_flickers) / raw_flickers) * 100.0 if raw_flickers > 0 else 100.0
        )

        return {
            "mog2_only_pred": mog2_only_pred,
            "raw_hybrid_pred": raw_hybrid_pred,
            "smooth_pred": smooth_pred,
            "hybrid_scores": hybrid_scores,
            "ema_scores": ema_scores,
            "edge_scores": edge_scores_log,
            "hsv_scores": hsv_scores_log,
            "mog_scores": mog_scores_log,
            "mog2_masks": mog2_masks,
            "canny_maps": canny_maps,
            "annotated_frames": annotated_frames,
            "metrics": {
                "mog2_only_accuracy_pct": mog2_acc,
                "raw_hybrid_accuracy_pct": raw_acc,
                "smoothed_accuracy_pct": smooth_acc,
                "raw_false_flickers": raw_flickers,
                "smoothed_false_flickers": smooth_flickers,
                "flicker_reduction_pct": flicker_reduction,
                "clip_peak_occupancy_pct": float(np.max(smooth_pred.sum(axis=1)) / n_bays * 100.0),
            },
        }

    def render_hud_frame(
        self,
        frame_bgr: np.ndarray,
        bay_states: np.ndarray,
        bay_scores: np.ndarray,
        mog2_mask: np.ndarray,
        canny_map: np.ndarray,
        frame_idx: int,
        total_frames: int,
    ) -> np.ndarray:
        """Render green/red perspective bay overlays, confidence tags, diagnostic inset, and live HUD."""
        vis = frame_bgr.copy()
        overlay = frame_bgr.copy()

        for b, roi in enumerate(self.rois):
            occupied = int(bay_states[b]) == 1
            fill_color = (42, 46, 220) if occupied else (65, 195, 55)  # BGR Red vs Green
            border_color = (70, 80, 255) if occupied else (95, 240, 85)
            cv2.fillPoly(overlay, [roi.cam_poly], fill_color)
            cv2.polylines(vis, [roi.cam_poly], isClosed=True, color=border_color, thickness=2, lineType=cv2.LINE_AA)

        vis = cv2.addWeighted(overlay, 0.28, vis, 0.72, 0.0)

        # Draw per-bay status badges
        for b, roi in enumerate(self.rois):
            occupied = int(bay_states[b]) == 1
            border_color = (75, 85, 255) if occupied else (95, 240, 85)
            cv2.polylines(vis, [roi.cam_poly], isClosed=True, color=border_color, thickness=2, lineType=cv2.LINE_AA)

            cx, cy = roi.centroid
            tag = f"{roi.bay_id}:{'OCC' if occupied else 'FREE'}"
            badge_bg = (28, 30, 145) if occupied else (28, 105, 32)
            cv2.rectangle(vis, (cx - 38, cy - 13), (cx + 38, cy + 11), badge_bg, -1)
            cv2.rectangle(vis, (cx - 38, cy - 13), (cx + 38, cy + 11), border_color, 1)
            cv2.putText(
                vis,
                tag,
                (cx - 33, cy + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.39,
                (245, 248, 250),
                1,
                cv2.LINE_AA,
            )

        # Top Smart-City HUD Bar
        n_total = len(self.rois)
        n_occ = int(np.sum(bay_states))
        n_free = n_total - n_occ
        occ_pct = (n_occ / n_total) * 100.0

        hud_bar = vis.copy()
        cv2.rectangle(hud_bar, (0, 0), (vis.shape[1], 54), (18, 22, 28), -1)
        vis = cv2.addWeighted(hud_bar, 0.84, vis, 0.16, 0.0)

        cv2.putText(
            vis,
            "SMART CAMPUS PARKING MONITOR  |  HYBRID MOG2 + EDGE/HSV + HYSTERESIS",
            (16, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (195, 215, 235),
            1,
            cv2.LINE_AA,
        )

        # Free-bay counter pill
        pill_color = (42, 150, 52) if n_free >= 3 else ((30, 140, 220) if n_free >= 1 else (38, 42, 200))
        cv2.rectangle(vis, (16, 28), (182, 49), pill_color, -1)
        cv2.putText(
            vis,
            f"FREE BAYS: {n_free:02d} / {n_total:02d}",
            (24, 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            vis,
            f"OCCUPIED: {n_occ:02d} ({occ_pct:4.1f}%)   |   FRAME: {frame_idx + 1:02d}/{total_frames:02d}",
            (198, 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (230, 236, 242),
            1,
            cv2.LINE_AA,
        )

        # Diagnostic Mini-Inset (Canny structural edges + MOG2 motion in top-right corner)
        inset_w, inset_h = 156, 86
        diag_bgr = np.zeros((mog2_mask.shape[0], mog2_mask.shape[1], 3), dtype=np.uint8)
        diag_bgr[..., 1] = canny_map               # Green = Canny structural edges
        diag_bgr[..., 2] = mog2_mask               # Red = MOG2 active motion foreground
        diag_bgr[..., 0] = (canny_map // 2)
        inset = cv2.resize(diag_bgr, (inset_w, inset_h), interpolation=cv2.INTER_AREA)

        ix0, iy0 = vis.shape[1] - inset_w - 12, 62
        cv2.rectangle(vis, (ix0 - 2, iy0 - 16), (ix0 + inset_w + 2, iy0 + inset_h + 2), (20, 24, 30), -1)
        vis[iy0 : iy0 + inset_h, ix0 : ix0 + inset_w] = inset
        cv2.rectangle(vis, (ix0 - 2, iy0 - 16), (ix0 + inset_w + 2, iy0 + inset_h + 2), (140, 155, 170), 1)
        cv2.putText(
            vis,
            "Edges(G) + MOG2(R)",
            (ix0 + 4, iy0 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (220, 230, 240),
            1,
            cv2.LINE_AA,
        )

        return vis


def save_result_summary(
    results: Dict[str, Any],
    day_sim: Dict[str, Any],
    gt: np.ndarray,
    bay_ids: List[str],
    out_path: Path,
) -> Dict[str, float]:
    """Render 4-panel result summary including Stretch-Goal Daily Occupancy & Peak-Hour Utilization Chart."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15.5, 9.8), dpi=160)
    fig.patch.set_facecolor("#0f141b")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0], hspace=0.28, wspace=0.20)

    text_color = "#e8eef5"
    muted_color = "#9fb0c3"
    panel_bg = "#161d27"

    # Panel A: Annotated HUD Camera Frame (mid-sequence frame with shadow + high activity)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(panel_bg)
    showcase_idx = 14
    hud_rgb = cv2.cvtColor(results["annotated_frames"][showcase_idx], cv2.COLOR_BGR2RGB)
    ax1.imshow(hud_rgb)
    ax1.set_title(
        f"A. Calibrated Perspective Bay HUD (Frame {showcase_idx + 1}/30 — Moving Diagonal Shadow)",
        color=text_color,
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax1.axis("off")

    # Panel B: Ablation & Temporal Hysteresis Trace on Transient-Clipped Bay + Arriving Bay
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(panel_bg)
    frames_x = np.arange(1, gt.shape[0] + 1)
    # Plot Bay B02 (arrives t=5, stays stationary t=5..23 -> MOG2 fades while Hybrid holds!)
    b_stat = 1
    ax2.plot(
        frames_x,
        results["mog_scores"][:, b_stat],
        "--",
        color="#ff7b72",
        lw=1.7,
        label="B02 MOG2 Foreground Score (fades when parked)",
    )
    ax2.plot(
        frames_x,
        results["ema_scores"][:, b_stat],
        "-",
        color="#58a6ff",
        lw=2.3,
        label="B02 Hybrid Edge+HSV+MOG2 EMA Score",
    )
    # Plot Bay B04 (empty bay hit by moving shadow & frame 7/20 transient aisle car clips)
    b_flick = 3
    ax2.plot(
        frames_x,
        results["hybrid_scores"][:, b_flick],
        ":",
        color="#f2cc60",
        lw=1.8,
        label="B04 Raw Single-Frame Score (aisle flicker spikes)",
    )
    ax2.plot(
        frames_x,
        results["ema_scores"][:, b_flick],
        "-",
        color="#3fb950",
        lw=2.1,
        label="B04 Smoothed EMA Score (hysteresis stabilized)",
    )
    ax2.axhspan(0.37, 0.50, color="#8b949e", alpha=0.18, label="Hysteresis Deadband [0.37, 0.50]")
    ax2.set_ylim(-0.04, 1.18)
    ax2.set_xlim(1, 30)
    ax2.set_xlabel("Time-Lapse Frame", color=muted_color, fontsize=9.5)
    ax2.set_ylabel("Normalized Occupancy Score", color=muted_color, fontsize=9.5)
    ax2.set_title(
        "B. Stationary Retention & Hysteresis Flicker Suppression",
        color=text_color,
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax2.tick_params(colors=muted_color, labelsize=8.5)
    ax2.grid(True, color="#263242", linestyle="--", linewidth=0.6, alpha=0.7)
    for spine in ax2.spines.values():
        spine.set_color("#2d3a4b")
    ax2.legend(loc="upper right", fontsize=7.8, facecolor="#111720", edgecolor="#2d3a4b", labelcolor=text_color)

    # Panel C: Per-Bay Spatio-Temporal Occupancy Matrix (Smoothed Predictions vs GT Mismatches)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor(panel_bg)
    pred = results["smooth_pred"].T  # (12, 30)
    gt_t = gt.T
    # Color-code: 0=Free (dark green), 1=Correct Occupied (bright green-teal), 2=Mismatch (amber/red)
    vis_grid = np.zeros((12, 30, 3), dtype=np.float32)
    for b in range(12):
        for t in range(30):
            if pred[b, t] == 0 and gt_t[b, t] == 0:
                vis_grid[b, t] = (0.14, 0.24, 0.19)
            elif pred[b, t] == 1 and gt_t[b, t] == 1:
                vis_grid[b, t] = (0.24, 0.74, 0.44)
            else:
                vis_grid[b, t] = (0.96, 0.42, 0.28)

    ax3.imshow(vis_grid, aspect="auto", interpolation="nearest")
    ax3.set_yticks(np.arange(12))
    ax3.set_yticklabels(bay_ids, color=muted_color, fontsize=8.5)
    ax3.set_xticks(np.arange(0, 30, 3))
    ax3.set_xticklabels([str(i + 1) for i in range(0, 30, 3)], color=muted_color, fontsize=8.5)
    ax3.set_xlabel("Time-Lapse Frame Index", color=muted_color, fontsize=9.5)
    ax3.set_ylabel("Calibrated Parking Bay", color=muted_color, fontsize=9.5)
    m = results["metrics"]
    ax3.set_title(
        f"C. Per-Bay Occupancy Timeline — Accuracy: {m['smoothed_accuracy_pct']:.1f}% "
        f"(vs {m['mog2_only_accuracy_pct']:.1f}% MOG2-Only) | Flicker -{m['flicker_reduction_pct']:.0f}%",
        color=text_color,
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    for spine in ax3.spines.values():
        spine.set_color("#2d3a4b")

    # Panel D (Stretch Goal): Full-Day Campus Occupancy-Rate & Peak-Hour Utilization Chart
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(panel_bg)
    hours = day_sim["hours"]
    rates = day_sim["occupancy_rates"]

    ax4.fill_between(hours, 0, rates, color="#58a6ff", alpha=0.24)
    ax4.plot(hours, rates, color="#58a6ff", lw=2.4, label="Logged Occupancy Rate (%)")

    # Highlight peak utilization zone (>= 80% threshold)
    ax4.axhline(80.0, color="#f85149", linestyle="--", lw=1.3, label="High-Congestion Threshold (80%)")
    peak_mask = rates >= 80.0
    ax4.fill_between(hours, 80.0, np.maximum(rates, 80.0), where=peak_mask, color="#f85149", alpha=0.32, interpolate=True)

    peak_idx = int(np.argmax(rates))
    peak_hr = float(hours[peak_idx])
    peak_rate = float(rates[peak_idx])
    mean_day_rate = float(np.mean(rates))
    peak_label = day_sim["time_labels"][peak_idx]

    ax4.scatter([peak_hr], [peak_rate], color="#ffa657", s=65, zorder=5)
    ax4.annotate(
        f"Peak: {peak_rate:.1f}% (11/12 bays)\nat {peak_label}",
        xy=(peak_hr, peak_rate),
        xytext=(peak_hr + 1.4, min(98.0, peak_rate - 4.0)),
        arrowprops=dict(arrowstyle="->", color="#ffa657", lw=1.4),
        color="#ffd8b5",
        fontsize=8.8,
        fontweight="bold",
    )

    ax4.set_xlim(6.0, 22.0)
    ax4.set_ylim(0.0, 105.0)
    ax4.set_xticks(np.arange(6, 23, 2))
    ax4.set_xticklabels([f"{h:02d}:00" for h in range(6, 23, 2)], color=muted_color, fontsize=8.5)
    ax4.set_xlabel("Time of Day (Campus Telemetry Log)", color=muted_color, fontsize=9.5)
    ax4.set_ylabel("Lot Occupancy Rate (%)", color=muted_color, fontsize=9.5)
    ax4.set_title(
        f"D. Full-Day Utilization Curve — Peak: {peak_rate:.1f}% ({peak_label}) | Daily Mean: {mean_day_rate:.1f}%",
        color=text_color,
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax4.tick_params(colors=muted_color, labelsize=8.5)
    ax4.grid(True, color="#263242", linestyle="--", linewidth=0.6, alpha=0.7)
    for spine in ax4.spines.values():
        spine.set_color("#2d3a4b")
    ax4.legend(loc="upper left", fontsize=8.0, facecolor="#111720", edgecolor="#2d3a4b", labelcolor=text_color)

    fig.suptitle(
        "Smart Parking Occupancy Counter — Perspective ROI Calibration, Hybrid MOG2 + Edge/HSV & Temporal Hysteresis",
        color="#ffffff",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )

    fig.savefig(str(out_path), dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    return {
        "daily_peak_occupancy_pct": peak_rate,
        "daily_peak_time": peak_label,
        "daily_mean_occupancy_pct": mean_day_rate,
    }
