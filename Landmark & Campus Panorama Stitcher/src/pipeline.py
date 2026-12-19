"""Automatic N-image pairwise order discovery, RANSAC homography chaining, and multi-band feather blending."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class MultiStitchResult:
    recovered_order: List[int]
    anchor_index: int
    pairwise_inliers: List[Tuple[int, int, int, int]]  # (u, v, inliers, tentative)
    naive_panorama: np.ndarray
    blended_panorama: np.ndarray
    progressive_canvases: List[np.ndarray]
    seam_gradient_reduction_pct: float


def stitch_n_unordered_views(views_bgr: List[np.ndarray], ratio_thresh: float = 0.72) -> MultiStitchResult:
    """Discover linear camera chain from unordered views, anchor to center view, and multi-band feather blend."""
    n = len(views_bgr)
    sift = cv2.SIFT_create()
    kps, descs = [], []
    for img in views_bgr:
        kp, des = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
        kps.append(kp)
        descs.append(des)

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    inlier_mat = np.zeros((n, n), dtype=np.int32)
    tent_mat = np.zeros((n, n), dtype=np.int32)
    H_pair: Dict[Tuple[int, int], np.ndarray] = {}  # H_pair[(src, dst)] maps src -> dst

    for i in range(n):
        for j in range(i + 1, n):
            knn = matcher.knnMatch(descs[i], descs[j], k=2)
            good = [m for m, nb in knn if m.distance < ratio_thresh * nb.distance]
            tent_mat[i, j] = tent_mat[j, i] = len(good)
            if len(good) >= 12:
                pts_i = np.float32([kps[i][m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                pts_j = np.float32([kps[j][m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                H_ij, mask = cv2.findHomography(pts_i, pts_j, cv2.RANSAC, 4.0)
                if H_ij is not None and mask is not None:
                    inl = int(mask.ravel().sum())
                    inlier_mat[i, j] = inlier_mat[j, i] = inl
                    H_pair[(i, j)] = H_ij
                    H_pair[(j, i)] = np.linalg.inv(H_ij)

    # Build maximum-weight path (greedy MST chain from strongest edge, then orient left-to-right via translation tx)
    visited = []
    u0, v0 = np.unravel_index(np.argmax(inlier_mat), inlier_mat.shape)
    chain = [int(u0), int(v0)]
    remaining = set(range(n)) - set(chain)
    while remaining:
        best_score = -1
        best_node = -1
        prepend = False
        for cand in remaining:
            s_left = inlier_mat[cand, chain[0]]
            s_right = inlier_mat[chain[-1], cand]
            if s_left > best_score:
                best_score = s_left
                best_node = cand
                prepend = True
            if s_right > best_score:
                best_score = s_right
                best_node = cand
                prepend = False
        if prepend:
            chain.insert(0, int(best_node))
        else:
            chain.append(int(best_node))
        remaining.remove(best_node)

    # Orient chain left-to-right: if chain[0] maps to right side of chain[1] (tx > 0), reverse chain
    H_01 = H_pair[(chain[0], chain[1])]
    if H_01[0, 2] > 0:
        chain.reverse()

    # Anchor to central view in chain to minimize perspective distortion at periphery
    mid_pos = len(chain) // 2
    anchor = chain[mid_pos]
    H_to_anchor: Dict[int, np.ndarray] = {anchor: np.eye(3, dtype=np.float64)}
    for pos in range(mid_pos - 1, -1, -1):
        u, v = chain[pos], chain[pos + 1]
        H_to_anchor[u] = H_to_anchor[v] @ H_pair[(u, v)]
    for pos in range(mid_pos + 1, len(chain)):
        u, v = chain[pos], chain[pos - 1]
        H_to_anchor[u] = H_to_anchor[v] @ H_pair[(u, v)]

    pairwise_stats = [
        (chain[k], chain[k + 1], int(inlier_mat[chain[k], chain[k + 1]]), int(tent_mat[chain[k], chain[k + 1]]))
        for k in range(len(chain) - 1)
    ]

    # Global bounding canvas
    all_corners = []
    for idx in chain:
        h, w = views_bgr[idx].shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        all_corners.append(cv2.perspectiveTransform(c, H_to_anchor[idx]))
    pts_all = np.vstack(all_corners)
    xmin, ymin = np.int32(np.floor(pts_all.min(axis=0).ravel()))
    xmax, ymax = np.int32(np.ceil(pts_all.max(axis=0).ravel()))
    T = np.array([[1.0, 0.0, -xmin], [0.0, 1.0, -ymin], [0.0, 0.0, 1.0]], dtype=np.float64)
    out_w, out_h = int(xmax - xmin), int(ymax - ymin)

    # 2-Band Laplacian + Distance-Transform Feather Blending + Progressive canvases
    acc_low = np.zeros((out_h, out_w, 3), dtype=np.float32)
    acc_high = np.zeros((out_h, out_w, 3), dtype=np.float32)
    acc_w_low = np.zeros((out_h, out_w, 1), dtype=np.float32)
    acc_w_high = np.zeros((out_h, out_w, 1), dtype=np.float32)
    naive = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    seam_zone = np.zeros((out_h, out_w), dtype=np.uint8)
    union_mask = np.zeros((out_h, out_w), dtype=np.uint8)
    progressive: List[np.ndarray] = []

    # Build order outward from anchor so progressive GIF frames grow naturally
    build_seq = [anchor] + [x for x in chain if x != anchor]
    for idx in build_seq:
        img = views_bgr[idx]
        h, w = img.shape[:2]
        M = T @ H_to_anchor[idx]
        warped = cv2.warpPerspective(img, M, (out_w, out_h))
        mask = cv2.warpPerspective(np.full((h, w), 255, dtype=np.uint8), M, (out_w, out_h))
        valid = mask > 127

        # Track overlap seam borders for seam-artifact metric
        overlap = (union_mask > 0) & valid
        if np.any(overlap):
            edge = cv2.morphologyEx(valid.astype(np.uint8) * 255, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
            seam_zone |= ((edge > 0) & (union_mask > 0)).astype(np.uint8)
        union_mask[valid] = 255

        naive[valid] = warped[valid]

        dist_w = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        w_low = (dist_w + 1e-4)[:, :, None] * valid[:, :, None]
        w_high = (np.power(dist_w, 2.5) + 1e-4)[:, :, None] * valid[:, :, None]

        wf = warped.astype(np.float32)
        low_band = cv2.GaussianBlur(wf, (31, 31), 9.0)
        high_band = wf - low_band

        acc_low += low_band * w_low
        acc_w_low += w_low
        acc_high += high_band * w_high
        acc_w_high += w_high

        cur_blend = (acc_low / np.maximum(acc_w_low, 1e-4)) + (acc_high / np.maximum(acc_w_high, 1e-4))
        cur_u8 = np.clip(cur_blend, 0, 255).astype(np.uint8)
        cur_u8[union_mask == 0] = 0
        progressive.append(cur_u8)

    blended = progressive[-1]

    # Measure horizontal gradient spike across overlap boundary (naive overwrite vs multi-band blend)
    gx_naive = np.abs(cv2.Sobel(cv2.cvtColor(naive, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0, ksize=3))
    gx_blend = np.abs(cv2.Sobel(cv2.cvtColor(blended, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0, ksize=3))
    sz = seam_zone > 0
    seam_red = 0.0
    if np.any(sz):
        n_err = float(gx_naive[sz].mean())
        b_err = float(gx_blend[sz].mean())
        seam_red = max(0.0, (n_err - b_err) / max(n_err, 1e-5) * 100.0)

    return MultiStitchResult(
        recovered_order=chain,
        anchor_index=anchor,
        pairwise_inliers=pairwise_stats,
        naive_panorama=naive,
        blended_panorama=blended,
        progressive_canvases=progressive,
        seam_gradient_reduction_pct=seam_red,
    )
