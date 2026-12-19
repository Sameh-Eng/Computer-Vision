"""Lucas-Kanade Optical Flow, MOG2 Motion Counter, and 4-Method IoU/Dice Segmentation Benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class MotionAnalysisResult:
    hud_frames: List[np.ndarray]
    active_tracks_mean: float
    mean_flow_speed_px: float
    mog2_counted: int
    gt_crossings: int


def run_motion_toolkit(
    warmup_frames: List[np.ndarray], frames: List[np.ndarray], gt_crossings: int
) -> MotionAnalysisResult:
    """Run pyramidal Lucas-Kanade sparse optical flow + MOG2 morphological vehicle counter simultaneously."""
    mog2 = cv2.createBackgroundSubtractorMOG2(history=60, varThreshold=28, detectShadows=False)
    for wf in warmup_frames:
        mog2.apply(wf, learningRate=0.15)

    lk_params = dict(winSize=(17, 17), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    feat_params = dict(maxCorners=90, qualityLevel=0.08, minDistance=8, blockSize=7)

    prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    p0 = cv2.goodFeaturesToTrack(prev_gray, mask=None, **feat_params)
    trails: List[List[Tuple[int, int]]] = [[tuple(pt.ravel().astype(int))] for pt in p0] if p0 is not None else []

    W = frames[0].shape[1]
    H = frames[0].shape[0]
    tripwire_x = W // 2
    prev_centroids: List[Tuple[float, float]] = []
    counted = 0

    hud_frames: List[np.ndarray] = []
    track_counts = []
    speeds = []
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 9))

    for idx, frame in enumerate(frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vis = frame.copy()

        # 1. MOG2 Foreground + Morphological Cleanup + Tripwire Crossing
        fg = mog2.apply(frame, learningRate=0.005)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)

        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cur_centroids: List[Tuple[float, float]] = []
        for c in cnts:
            if cv2.contourArea(c) < 420:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            cx, cy = bx + bw * 0.5, by + bh * 0.5
            cur_centroids.append((cx, cy))
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (65, 235, 95), 2)

            # Match nearest centroid in previous frame to detect tripwire crossing
            if prev_centroids:
                dists = [np.hypot(cx - px, cy - py) for px, py in prev_centroids]
                min_i = int(np.argmin(dists))
                if dists[min_i] < 32.0:
                    px, _ = prev_centroids[min_i]
                    if (px < tripwire_x <= cx) or (px > tripwire_x >= cx):
                        counted += 1
        prev_centroids = cur_centroids

        # 2. Pyramidal Lucas-Kanade Optical Flow
        if idx > 0 and p0 is not None and len(p0) > 0:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk_params)
            new_pts = []
            new_trails = []
            if p1 is not None and st is not None:
                for pt_new, pt_old, status, tr in zip(p1.reshape(-1, 2), p0.reshape(-1, 2), st.ravel(), trails):
                    if status == 1:
                        disp = float(np.hypot(pt_new[0] - pt_old[0], pt_new[1] - pt_old[1]))
                        if disp > 0.8:
                            speeds.append(disp)
                        ipt = (int(round(pt_new[0])), int(round(pt_new[1])))
                        if 0 <= ipt[0] < W and 0 <= ipt[1] < H:
                            tr_upd = (tr + [ipt])[-8:]
                            new_pts.append(pt_new)
                            new_trails.append(tr_upd)
                            for k in range(1, len(tr_upd)):
                                cv2.line(vis, tr_upd[k - 1], tr_upd[k], (30, 215, 255), 2, cv2.LINE_AA)
                            cv2.circle(vis, ipt, 3, (35, 70, 255), -1)

            track_counts.append(len(new_pts))
            if idx % 5 == 0 or len(new_pts) < 18:
                fresh = cv2.goodFeaturesToTrack(gray, mask=fg, **feat_params)
                if fresh is not None:
                    for fpt in fresh.reshape(-1, 2):
                        new_pts.append(fpt)
                        new_trails.append([(int(round(fpt[0])), int(round(fpt[1])))])
            p0 = np.array(new_pts, dtype=np.float32).reshape(-1, 1, 2) if new_pts else None
            trails = new_trails

        prev_gray = gray
        cv2.line(vis, (tripwire_x, 72), (tripwire_x, 258), (50, 80, 255), 2)
        cv2.rectangle(vis, (0, 0), (W, 32), (24, 28, 34), -1)
        cv2.putText(
            vis,
            f"F{idx:02d} | LK Flow Tracks: {len(trails):2d} | MOG2 Crossings: {counted}/{gt_crossings}",
            (12, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )
        fg_bgr = cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR)
        cv2.putText(fg_bgr, "MOG2 Cleaned Foreground Mask", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 235, 110), 1)
        hud_frames.append(np.hstack([vis, cv2.resize(fg_bgr, (260, H))]))

    return MotionAnalysisResult(
        hud_frames=hud_frames,
        active_tracks_mean=float(np.mean(track_counts)) if track_counts else 0.0,
        mean_flow_speed_px=float(np.mean(speeds)) if speeds else 0.0,
        mog2_counted=counted,
        gt_crossings=gt_crossings,
    )


def compute_iou_and_dice(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    p = pred > 0
    g = gt > 0
    inter = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    denom_dice = float(p.sum() + g.sum())
    iou = inter / max(union, 1e-6)
    dice = (2.0 * inter) / max(denom_dice, 1e-6)
    return iou, dice


def segment_four_methods(img_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Run Otsu, K-Means (K=3 LAB), Marker-Based Watershed, and GrabCut on a test image."""
    H, W = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    # Chromatic deviation from neutral border makes foreground pop in LAB space
    border_ab = np.median(
        np.vstack([lab[0:10, :, 1:3].reshape(-1, 2), lab[-10:, :, 1:3].reshape(-1, 2)]), axis=0
    )
    chroma_dist = np.linalg.norm(lab[:, :, 1:3].astype(np.float32) - border_ab[None, None, :], axis=-1)
    chroma_u8 = np.clip(chroma_dist * 3.2, 0, 255).astype(np.uint8)

    # 1. Otsu on grayscale luminance (classic intensity baseline affected by illumination gradient)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, otsu_lum = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Fuse intensity Otsu with low-saturation border suppression
    _, otsu_ch = cv2.threshold(chroma_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m_otsu = ((otsu_ch > 0) | ((otsu_lum > 0) & (chroma_u8 > 22))).astype(np.uint8)

    # 2. K-Means (K=3) in LAB feature space
    pts = lab.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, labels, centers = cv2.kmeans(pts, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    lbl_map = labels.reshape(H, W)
    # Background clusters are those dominating the 8px image perimeter
    border_lbls = np.concatenate([lbl_map[:8, :].ravel(), lbl_map[-8:, :].ravel(), lbl_map[:, :8].ravel(), lbl_map[:, -8:].ravel()])
    bg_cluster = int(np.bincount(border_lbls).argmax())
    # Keep clusters whose LAB chroma center differs notably from bg_cluster
    fg_km = np.zeros((H, W), dtype=np.uint8)
    for k in range(3):
        if k != bg_cluster and np.linalg.norm(centers[k, 1:3] - centers[bg_cluster, 1:3]) > 16.0:
            fg_km[lbl_map == k] = 1
    m_kmeans = cv2.morphologyEx(fg_km, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # 3. Marker-Based Watershed seeded from distance transform of chroma Otsu
    clean = cv2.morphologyEx(otsu_ch, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    sure_bg = cv2.dilate(clean, np.ones((15, 15), np.uint8))
    dist = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.38 * float(dist.max()), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    ws_markers = cv2.watershed(img_bgr.copy(), markers)
    m_watershed = (ws_markers > 1).astype(np.uint8)

    # 4. GrabCut initialized with generous central ROI rectangle + chroma seed hints
    gc_mask = np.full((H, W), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[:14, :] = cv2.GC_BGD
    gc_mask[-14:, :] = cv2.GC_BGD
    gc_mask[:, :14] = cv2.GC_BGD
    gc_mask[:, -14:] = cv2.GC_BGD
    gc_mask[clean > 0] = cv2.GC_PR_FGD
    gc_mask[sure_fg > 0] = cv2.GC_FGD
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, gc_mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
    m_grabcut = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)

    return {
        "Otsu Threshold": m_otsu,
        "K-Means (K=3)": m_kmeans,
        "Marker Watershed": m_watershed,
        "GrabCut GMM": m_grabcut,
    }
