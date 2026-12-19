"""MOG2 detection, PyTorch CNN crop classifier, centroid line-crossing counter, and homography speed estimator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from src.utils import (
    CLASS_COLORS_BGR,
    CLASS_NAMES,
    COUNT_LINE_Y,
    FPS,
    FRAME_H,
    FRAME_W,
    ROAD_IMG_QUAD,
    SimVehicle,
    extract_square_crop_tensor,
    get_road_homographies,
    pixel_to_world,
    world_to_pixel,
)


class VehicleCropCNN(nn.Module):
    """Lightweight 3-block CNN for 4-class 48x48 vehicle crop classification."""

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 20, kernel_size=3, padding=1),
            nn.BatchNorm2d(20),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 24x24
            nn.Conv2d(20, 40, kernel_size=3, padding=1),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 12x12
            nn.Conv2d(40, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def train_crop_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    seed: int = 42,
) -> Tuple[VehicleCropCNN, Dict[str, object]]:
    """Train VehicleCropCNN on CPU and return trained model + evaluation metrics."""
    torch.manual_seed(seed)
    model = VehicleCropCNN(num_classes=len(CLASS_NAMES))
    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    train_losses: List[float] = []
    val_accs: List[float] = []
    x_val_t = torch.from_numpy(x_val)

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)
        train_losses.append(running_loss / len(x_train))

        model.eval()
        with torch.no_grad():
            preds = model(x_val_t).argmax(dim=1).numpy()
            val_accs.append(float(accuracy_score(y_val, preds)))

    model.eval()
    with torch.no_grad():
        val_preds = model(x_val_t).argmax(dim=1).numpy()
    cm = confusion_matrix(y_val, val_preds, labels=[0, 1, 2, 3])
    final_acc = float(accuracy_score(y_val, val_preds)) * 100.0

    return model, {
        "val_accuracy_pct": final_acc,
        "confusion_matrix": cm,
        "train_losses": train_losses,
        "val_accs": val_accs,
    }


@dataclass
class VehicleTrack:
    """Tracked vehicle state with temporal CNN class voting and homography world trajectory."""

    track_id: int
    last_frame: int
    centroids_px: List[Tuple[float, float]] = field(default_factory=list)
    bboxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    interior_world_pts: List[Tuple[int, float, float]] = field(default_factory=list)  # (frame_idx, X_m, Y_m)
    prob_sum: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    crossed: bool = False
    crossed_class: int = -1
    speed_estimates_kmh: List[float] = field(default_factory=list)

    @property
    def pred_class(self) -> int:
        return int(np.argmax(self.prob_sum))

    @property
    def current_speed_kmh(self) -> float:
        if not self.speed_estimates_kmh:
            return 0.0
        return float(np.median(self.speed_estimates_kmh[-6:]))


class JunctionAnalyzer:
    """End-to-end MOG2 + Morphology + PyTorch CNN + Homography Speed & Line-Crossing pipeline."""

    def __init__(self, classifier: VehicleCropCNN, crop_size: int = 48) -> None:
        self.classifier = classifier
        self.crop_size = crop_size
        self.h_i2w, self.h_w2i = get_road_homographies()
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=60, varThreshold=26, detectShadows=True
        )
        # Precompute planar road ROI mask
        self.roi_mask = np.zeros((FRAME_H, FRAME_W), dtype=np.uint8)
        cv2.fillPoly(self.roi_mask, [ROAD_IMG_QUAD.astype(np.int32)], 255)
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 11))

        self.tracks: Dict[int, VehicleTrack] = {}
        self.next_track_id: int = 1
        self.class_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
        self.flash_countdown: int = 0

    def warmup(self, warmup_frames: List[np.ndarray]) -> None:
        for frame in warmup_frames:
            self.bg_sub.apply(frame, learningRate=0.18)

    def detect_foreground(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
        raw_fg = self.bg_sub.apply(frame, learningRate=0.004)
        # Strip MOG2 gray shadow pixels (value 127), keeping strict foreground (255)
        fg = np.where(raw_fg == 255, 255, 0).astype(np.uint8)
        fg = cv2.bitwise_and(fg, self.roi_mask)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel_open, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.kernel_close, iterations=2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bboxes: List[Tuple[int, int, int, int]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 95:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 8 or h < 14:
                continue
            bboxes.append((x, y, x + w, y + h))
        bboxes.sort(key=lambda b: (b[1], b[0]))
        return fg, bboxes

    def classify_crops(self, frame: np.ndarray, bboxes: List[Tuple[int, int, int, int]]) -> np.ndarray:
        if not bboxes:
            return np.zeros((0, 4), dtype=np.float32)
        batch = np.stack(
            [extract_square_crop_tensor(frame, x1, y1, x2, y2, self.crop_size) for (x1, y1, x2, y2) in bboxes]
        )
        self.classifier.eval()
        with torch.no_grad():
            logits = self.classifier(torch.from_numpy(batch))
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def step(self, frame_idx: int, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        fg_mask, bboxes = self.detect_foreground(frame)
        probs = self.classify_crops(frame, bboxes)

        detections = []
        for bbox, prob in zip(bboxes, probs):
            cx = 0.5 * (bbox[0] + bbox[2])
            cy = 0.5 * (bbox[1] + bbox[3])
            detections.append((cx, cy, bbox, prob))

        # Match detections to active tracks (seen within last 3 frames) via greedy Euclidean distance
        active_ids = [
            tid for tid, tr in self.tracks.items() if (frame_idx - tr.last_frame) <= 3
        ]
        used_tracks = set()
        used_dets = set()

        pairs = []
        for d_idx, (cx, cy, _, _) in enumerate(detections):
            for tid in active_ids:
                px, py = self.tracks[tid].centroids_px[-1]
                dist = float(np.hypot(cx - px, cy - py))
                if dist <= 62.0:
                    pairs.append((dist, d_idx, tid))
        pairs.sort(key=lambda item: item[0])

        for _, d_idx, tid in pairs:
            if d_idx in used_dets or tid in used_tracks:
                continue
            used_dets.add(d_idx)
            used_tracks.add(tid)
            cx, cy, bbox, prob = detections[d_idx]
            self._update_track(self.tracks[tid], frame_idx, cx, cy, bbox, prob)

        # Initialize new tracks for unmatched detections
        for d_idx, (cx, cy, bbox, prob) in enumerate(detections):
            if d_idx in used_dets:
                continue
            tr = VehicleTrack(track_id=self.next_track_id, last_frame=frame_idx)
            self.next_track_id += 1
            self.tracks[tr.track_id] = tr
            self._update_track(tr, frame_idx, cx, cy, bbox, prob)

        hud_frame = self.render_hud(frame_idx, frame)
        return hud_frame, fg_mask

    def _update_track(
        self,
        tr: VehicleTrack,
        frame_idx: int,
        cx: float,
        cy: float,
        bbox: Tuple[int, int, int, int],
        prob: np.ndarray,
    ) -> None:
        prev_cy = tr.centroids_px[-1][1] if tr.centroids_px else None
        tr.last_frame = frame_idx
        tr.centroids_px.append((cx, cy))
        tr.bboxes.append(bbox)
        # Weight interior unclipped crops more strongly for classification stability
        is_unclipped = (bbox[1] >= 64) and (bbox[3] <= 355)
        weight = 1.5 if is_unclipped else 0.6
        tr.prob_sum += weight * prob.astype(np.float64)

        # Calibrated homography speed estimation on unclipped road detections
        if is_unclipped:
            xm, ym = pixel_to_world(cx, cy, self.h_i2w)
            if tr.interior_world_pts:
                # Use up to 3-frame baseline for low-variance velocity estimate
                ref_f, ref_x, ref_y = tr.interior_world_pts[max(0, len(tr.interior_world_pts) - 3)]
                dt_frames = frame_idx - ref_f
                if dt_frames > 0:
                    dist_m = float(np.hypot(xm - ref_x, ym - ref_y))
                    v_kmh = (dist_m * FPS / dt_frames) * 3.6
                    if 10.0 <= v_kmh <= 130.0:
                        tr.speed_estimates_kmh.append(v_kmh)
            tr.interior_world_pts.append((frame_idx, xm, ym))

        # Check virtual counting line crossing (bidirectional)
        if (not tr.crossed) and (prev_cy is not None):
            crossed_south = prev_cy < COUNT_LINE_Y <= cy
            crossed_north = prev_cy > COUNT_LINE_Y >= cy
            if crossed_south or crossed_north:
                tr.crossed = True
                tr.crossed_class = tr.pred_class
                self.class_counts[tr.crossed_class] += 1
                self.flash_countdown = 2

    def render_hud(self, frame_idx: int, frame: np.ndarray) -> np.ndarray:
        vis = frame.copy()

        # Subtle planar homography 10m distance markers along left curb
        for ym_tick in (10.0, 20.0, 30.0):
            ux, vy = world_to_pixel(0.0, ym_tick, self.h_w2i)
            ux_r, vy_r = world_to_pixel(14.0, ym_tick, self.h_w2i)
            cv2.line(vis, (int(ux), int(vy)), (int(ux) + 12, int(vy)), (180, 230, 255), 1, cv2.LINE_AA)
            cv2.line(vis, (int(ux_r) - 12, int(vy_r)), (int(ux_r), int(vy_r)), (180, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"{int(ym_tick)}m",
                (max(4, int(ux) - 34), int(vy) + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (225, 240, 255),
                1,
                cv2.LINE_AA,
            )

        # Virtual counting line across road polygon at COUNT_LINE_Y
        line_col = (50, 255, 130) if self.flash_countdown > 0 else (0, 215, 255)
        line_thick = 3 if self.flash_countdown > 0 else 2
        if self.flash_countdown > 0:
            self.flash_countdown -= 1
        cv2.line(vis, (88, COUNT_LINE_Y), (552, COUNT_LINE_Y), line_col, line_thick, cv2.LINE_AA)
        cv2.putText(
            vis,
            "VIRTUAL COUNT LINE",
            (418, COUNT_LINE_Y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            line_col,
            1,
            cv2.LINE_AA,
        )

        # Draw active vehicle detections, centroid trails, class badges, and calibrated km/h speeds
        for tr in self.tracks.values():
            if tr.last_frame != frame_idx:
                continue
            x1, y1, x2, y2 = tr.bboxes[-1]
            cls_idx = tr.pred_class
            col = CLASS_COLORS_BGR[cls_idx]
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)

            # Trail
            pts = tr.centroids_px[-6:]
            for i in range(1, len(pts)):
                p0 = (int(round(pts[i - 1][0])), int(round(pts[i - 1][1])))
                p1 = (int(round(pts[i][0])), int(round(pts[i][1])))
                cv2.line(vis, p0, p1, col, 2, cv2.LINE_AA)
            cx, cy = int(round(pts[-1][0])), int(round(pts[-1][1]))
            cv2.circle(vis, (cx, cy), 3, (255, 255, 255), -1)

            spd = tr.current_speed_kmh
            short_cls = "Bus" if cls_idx == 1 else ("Moto" if cls_idx == 3 else CLASS_NAMES[cls_idx])
            spd_txt = f"{spd:.0f}km/h" if spd > 0 else "--"
            label = f"#{tr.track_id} {short_cls} {spd_txt}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
            ly = max(68, y1 - 4)
            cv2.rectangle(vis, (x1, ly - th - 4), (x1 + tw + 6, ly + 2), (24, 28, 34), -1)
            cv2.putText(
                vis, label, (x1 + 3, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA
            )

        # Top telemetry bar
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (FRAME_W, 52), (20, 24, 30), -1)
        cv2.addWeighted(overlay, 0.86, vis, 0.14, 0, vis)

        total_crossed = sum(self.class_counts.values())
        cv2.putText(
            vis,
            f"CAIRO JUNCTION MONITOR | Frame {frame_idx + 1:02d}/28 | Total Crossed: {total_crossed}",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (240, 245, 250),
            1,
            cv2.LINE_AA,
        )

        x_cursor = 10
        for cls_idx, cname in enumerate(CLASS_NAMES):
            txt = f"{cname}: {self.class_counts[cls_idx]}"
            cv2.putText(
                vis,
                txt,
                (x_cursor, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                CLASS_COLORS_BGR[cls_idx],
                1,
                cv2.LINE_AA,
            )
            x_cursor += 155 if cls_idx == 1 else 135

        return vis


def evaluate_speed_and_counts(
    analyzer: JunctionAnalyzer,
    sim_vehicles: List[SimVehicle],
    gt_counts: Dict[int, int],
) -> Dict[str, object]:
    """Match completed vehicle tracks against ground-truth simulated vehicles and compute accuracy metrics."""
    _, h_w2i = get_road_homographies()
    speed_records = []

    for sv in sim_vehicles:
        # Compute GT world trajectory points to match to closest track
        best_tid = None
        best_dist = 1e9
        for tid, tr in analyzer.tracks.items():
            if not tr.interior_world_pts:
                continue
            dists = []
            for f_idx, xm, ym in tr.interior_world_pts:
                gt_ym = sv.start_y_m + sv.direction * (sv.speed_kmh / 3.6) * (f_idx / FPS)
                dists.append(float(np.hypot(xm - sv.lane_x_m, ym - gt_ym)))
            mean_d = float(np.mean(dists))
            if mean_d < best_dist:
                best_dist = mean_d
                best_tid = tid

        if best_tid is not None and analyzer.tracks[best_tid].speed_estimates_kmh:
            tr = analyzer.tracks[best_tid]
            est_kmh = float(np.median(tr.speed_estimates_kmh))
            err_kmh = abs(est_kmh - sv.speed_kmh)
            speed_records.append(
                {
                    "veh_id": sv.veh_id,
                    "track_id": best_tid,
                    "true_class": CLASS_NAMES[sv.cls_idx],
                    "pred_class": CLASS_NAMES[tr.pred_class],
                    "gt_speed_kmh": sv.speed_kmh,
                    "est_speed_kmh": est_kmh,
                    "abs_err_kmh": err_kmh,
                }
            )

    mean_speed_err = float(np.mean([r["abs_err_kmh"] for r in speed_records])) if speed_records else 99.0

    total_gt = sum(gt_counts.values())
    abs_count_diff = sum(abs(analyzer.class_counts[c] - gt_counts[c]) for c in range(4))
    count_acc_pct = max(0.0, (1.0 - abs_count_diff / max(1, total_gt)) * 100.0)

    return {
        "gt_counts": gt_counts,
        "pred_counts": dict(analyzer.class_counts),
        "count_accuracy_pct": count_acc_pct,
        "speed_records": speed_records,
        "mean_speed_mae_kmh": mean_speed_err,
    }


def save_result_summary(
    hud_frame_sample: np.ndarray,
    fg_mask_sample: np.ndarray,
    cnn_metrics: Dict[str, object],
    eval_metrics: Dict[str, object],
    out_path: Path,
) -> None:
    """Render 4-panel publication-grade summary figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    # Panel 1: Annotated Junction HUD frame
    ax = axes[0, 0]
    ax.imshow(cv2.cvtColor(hud_frame_sample, cv2.COLOR_BGR2RGB))
    ax.set_title(
        "1. Live Junction HUD (MOG2 + CNN + Homography km/h)",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
    )
    ax.axis("off")

    # Panel 2: MOG2 Cleaned Foreground Mask
    ax = axes[0, 1]
    ax.imshow(fg_mask_sample, cmap="inferno")
    ax.axhline(COUNT_LINE_Y, color="#22d3ee", linestyle="--", linewidth=1.8, label="Virtual Count Line")
    ax.legend(loc="upper right", fontsize=8.5, facecolor="#1e293b", labelcolor="#f8fafc")
    ax.set_title(
        "2. MOG2 Foreground + Morphological Cleanup (Shadows Stripped)",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
    )
    ax.axis("off")

    # Panel 3: Per-Class Virtual Line-Crossing Tally + CNN Accuracy
    ax = axes[1, 0]
    ax.set_facecolor("#1e293b")
    x = np.arange(len(CLASS_NAMES))
    width = 0.36
    gt_vals = [eval_metrics["gt_counts"][i] for i in range(4)]
    pr_vals = [eval_metrics["pred_counts"][i] for i in range(4)]
    b1 = ax.bar(x - width / 2, gt_vals, width, label="Ground Truth Crossings", color="#38bdf8")
    b2 = ax.bar(x + width / 2, pr_vals, width, label="MOG2 + CNN Detected", color="#34d399")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, color="#e2e8f0", fontsize=9.5)
    ax.set_ylabel("Vehicles Crossed", color="#e2e8f0")
    ax.set_ylim(0, max(gt_vals + pr_vals) + 1.2)
    ax.tick_params(colors="#cbd5e1")
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#94a3b8")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.08,
                f"{int(h)}",
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=9,
                fontweight="bold",
            )
    ax.legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8.5)
    ax.set_title(
        f"3. Line-Crossing Counts (Count Acc: {eval_metrics['count_accuracy_pct']:.1f}% | "
        f"Crop CNN Val Acc: {cnn_metrics['val_accuracy_pct']:.1f}%)",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
    )

    # Panel 4: Stretch Goal — Calibrated Homography Speed Estimation (GT vs Estimated km/h)
    ax = axes[1, 1]
    ax.set_facecolor("#1e293b")
    recs = eval_metrics["speed_records"]
    labels = [f"V{r['veh_id']}\n({r['pred_class'][:4]})" for r in recs]
    gt_spd = [r["gt_speed_kmh"] for r in recs]
    est_spd = [r["est_speed_kmh"] for r in recs]
    idx = np.arange(len(recs))
    ax.bar(idx - 0.18, gt_spd, 0.36, label="True Speed (km/h)", color="#fbbf24")
    ax.bar(idx + 0.18, est_spd, 0.36, label="Homography Est. (km/h)", color="#f472b6")
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, color="#e2e8f0", fontsize=8.5)
    ax.set_ylabel("Speed (km/h)", color="#e2e8f0")
    ax.set_ylim(0, max(gt_spd + est_spd) + 14)
    ax.tick_params(colors="#cbd5e1")
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#94a3b8")
    ax.legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8.5)
    ax.set_title(
        f"4. Homography Speed Calibration (MAE = {eval_metrics['mean_speed_mae_kmh']:.2f} km/h @ 15 FPS)",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
    )

    plt.tight_layout(pad=1.6)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
