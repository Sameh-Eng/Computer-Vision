"""Classical Document & ID Scanner pipeline: auto corner detection, Hough fallback, homography, and CamScanner enhancement."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from .utils import order_quad_points


def segment_document_mask(bgr: np.ndarray) -> np.ndarray:
    """Segment the document/ID foreground mask against textured/shadowed desk backgrounds.

    Models the outer border strip in smoothed CIE-Lab color space, computes per-pixel
    Mahalanobis distance from the desk appearance, applies Otsu thresholding, keeps the
    largest connected component, and fills internal text/table holes.
    """
    h, w = bgr.shape[:2]
    smooth = cv2.bilateralFilter(bgr, d=9, sigmaColor=55, sigmaSpace=55)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)

    margin = max(14, min(h, w) // 32)
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:margin, :] = True
    border_mask[-margin:, :] = True
    border_mask[:, :margin] = True
    border_mask[:, -margin:] = True

    bg_samples = lab[border_mask]
    bg_mean = np.median(bg_samples, axis=0)
    diff_bg = bg_samples - bg_mean
    cov = (diff_bg.T @ diff_bg) / max(1, len(bg_samples) - 1) + np.eye(3, dtype=np.float32) * 28.0
    inv_cov = np.linalg.inv(cov)

    delta = lab.reshape(-1, 3) - bg_mean
    mahal = np.sqrt(np.sum((delta @ inv_cov) * delta, axis=1)).reshape(h, w)

    # Background quantile threshold so dark colored ID/invoice headers AND bright paper
    # are both segmented cleanly against the desk background (avoiding bimodal Otsu bias).
    bg_p995 = float(np.percentile(mahal[border_mask], 99.5))
    thresh_val = max(3.6, bg_p995 * 1.35)
    binary = ((mahal > thresh_val).astype(np.uint8)) * 255

    # Keep largest foreground connected component
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fg = (labels == largest_label)
    fg = binary_fill_holes(fg)

    mask = (fg.astype(np.uint8)) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _refine_quad_via_side_fits(contour_pts: np.ndarray, rough_quad: np.ndarray) -> np.ndarray:
    """Refine 4 approximate corners to sub-pixel accuracy by fitting lines to the 4 straight sides."""
    quad = order_quad_points(rough_quad)
    pts = contour_pts.reshape(-1, 2).astype(np.float32)

    lines: list[tuple[float, float, float]] = []
    for i in range(4):
        p_a = quad[i]
        p_b = quad[(i + 1) % 4]
        seg = p_b - p_a
        seg_len = float(np.linalg.norm(seg)) + 1e-6
        unit = seg / seg_len

        rel = pts - p_a
        proj = rel @ unit
        perp = np.abs(rel[:, 0] * (-unit[1]) + rel[:, 1] * unit[0])

        # Keep interior 70% of each side within 4.5 px of the initial edge
        inliers = pts[(proj > 0.15 * seg_len) & (proj < 0.85 * seg_len) & (perp < 4.5)]
        if len(inliers) >= 12:
            vx, vy, x0, y0 = cv2.fitLine(inliers, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            a = float(-vy)
            b = float(vx)
            c = float(-(a * x0 + b * y0))
        else:
            a = float(-(p_b[1] - p_a[1]))
            b = float(p_b[0] - p_a[0])
            c = float(-(a * p_a[0] + b * p_a[1]))
        lines.append((a, b, c))

    # Intersect consecutive lines: (L3, L0)->TL, (L0, L1)->TR, (L1, L2)->BR, (L2, L3)->BL
    refined = []
    pairs = [(3, 0), (0, 1), (1, 2), (2, 3)]
    for i1, i2 in pairs:
        pt = _intersect_abc(lines[i1], lines[i2])
        refined.append(pt if pt is not None else quad[len(refined)])
    return order_quad_points(np.array(refined, dtype=np.float32))


def detect_corners_contour(mask: np.ndarray) -> np.ndarray | None:
    """Primary detector: Douglas-Peucker contour polygon approximation with convexity & solidity checks."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    h, w = mask.shape[:2]
    if area < 0.06 * (h * w):
        return None

    hull = cv2.convexHull(cnt)
    hull_area = max(1.0, cv2.contourArea(hull))
    solidity = area / hull_area

    # If a corner is occluded/bitten out, solidity drops below 0.992 or tight polygon
    # approximation (0.010 * peri) yields >4 vertices -> defer to Hough 4-edge intersection!
    if solidity < 0.992:
        return None

    peri = cv2.arcLength(cnt, True)
    for eps_factor in (0.009, 0.012, 0.016):
        approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = order_quad_points(approx.reshape(4, 2))
            if _quad_angles_valid(quad):
                return _refine_quad_via_side_fits(cnt, quad)
    return None


def _intersect_abc(l1: tuple[float, float, float], l2: tuple[float, float, float]) -> np.ndarray | None:
    """Intersect two 2D lines a*x + b*y + c = 0."""
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-7:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return np.array([x, y], dtype=np.float32)


def _rho_theta_to_abc(rho: float, theta: float) -> tuple[float, float, float]:
    """Convert polar line x*cos(theta) + y*sin(theta) = rho to a*x + b*y + c = 0."""
    return (float(np.cos(theta)), float(np.sin(theta)), float(-rho))


def _quad_angles_valid(quad: np.ndarray, min_deg: float = 48.0, max_deg: float = 135.0) -> bool:
    """Check that all 4 interior angles lie in a plausible perspective quadrilateral range."""
    for i in range(4):
        p_prev = quad[(i - 1) % 4]
        p_curr = quad[i]
        p_next = quad[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        cos_ang = np.clip(float(np.dot(v1, v2) / denom), -1.0, 1.0)
        deg = float(np.rad2deg(np.arccos(cos_ang)))
        if not (min_deg <= deg <= max_deg):
            return False
    return True


def detect_corners_hough_edges(mask: np.ndarray, bgr: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Stretch-goal fallback: intersect the 4 dominant Hough boundary lines (Top, Right, Bottom, Left).

    Even when a page corner is rounded, clipped, or occluded, the straight portions of the 4
    exterior edges produce strong peaks in `(rho, theta)` Hough space. We classify boundary
    Hough peaks relative to the mask centroid into {Top, Bottom, Left, Right}, refine each
    dominant line on its supporting boundary pixels, and intersect adjacent edge pairs.
    """
    h, w = mask.shape[:2]
    edges = cv2.Canny(mask, 50, 150)

    ys, xs = np.nonzero(mask)
    cx = float(np.mean(xs)) if len(xs) else w / 2.0
    cy = float(np.mean(ys)) if len(ys) else h / 2.0

    raw_lines = None
    for thresh in (55, 40, 28, 18):
        raw_lines = cv2.HoughLines(edges, rho=1.0, theta=np.pi / 180.0, threshold=thresh)
        if raw_lines is not None and len(raw_lines) >= 8:
            break

    if raw_lines is None:
        raise RuntimeError("HoughLines failed to find boundary lines on document mask.")

    # Partition candidate lines into Top, Bottom, Left, Right relative to document centroid (cx, cy)
    buckets: dict[str, tuple[float, float]] = {}
    edge_ys, edge_xs = np.nonzero(edges)
    edge_pts = np.stack([edge_xs, edge_ys], axis=-1).astype(np.float32)

    for entry in raw_lines[:, 0, :]:
        rho, theta = float(entry[0]), float(entry[1])
        nx, ny = float(np.cos(theta)), float(np.sin(theta))
        # Signed offset from centroid along normal (nx, ny)
        # Line satisfies nx*x + ny*y - rho = 0. Evaluate at centroid:
        # Vector from centroid to closest point on line is d_vec = (rho - (nx*cx + ny*cy)) * [nx, ny]
        signed_d = rho - (nx * cx + ny * cy)
        dx, dy = signed_d * nx, signed_d * ny
        if hypot := float(np.hypot(dx, dy)):
            if hypot < 30.0:
                continue

        # Classify horizontal-ish edges (|ny| >= |nx|) vs vertical-ish edges (|nx| > |ny|)
        if abs(ny) >= abs(nx):
            side = "top" if dy < 0 else "bottom"
        else:
            side = "left" if dx < 0 else "right"

        if side not in buckets:
            buckets[side] = (rho, theta)
        if len(buckets) == 4:
            break

    if len(buckets) < 4:
        # Fallback bounding box of mask if degenerate
        x, y, bw, bh = cv2.boundingRect(mask)
        fallback = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.float32)
        return fallback, list(buckets.values())

    # Least-squares line refinement on edge pixels within 3.5 px of each Hough peak
    abc_lines: dict[str, tuple[float, float, float]] = {}
    polar_lines: list[tuple[float, float]] = []
    for side in ("top", "right", "bottom", "left"):
        rho, theta = buckets[side]
        polar_lines.append((rho, theta))
        a0, b0, c0 = _rho_theta_to_abc(rho, theta)
        dists = np.abs(edge_pts[:, 0] * a0 + edge_pts[:, 1] * b0 + c0)
        inliers = edge_pts[dists < 3.5]
        if len(inliers) >= 20:
            vx, vy, x0, y0 = cv2.fitLine(inliers, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            a = float(-vy)
            b = float(vx)
            c = float(-(a * x0 + b * y0))
            abc_lines[side] = (a, b, c)
        else:
            abc_lines[side] = (a0, b0, c0)

    tl = _intersect_abc(abc_lines["left"], abc_lines["top"])
    tr = _intersect_abc(abc_lines["top"], abc_lines["right"])
    br = _intersect_abc(abc_lines["right"], abc_lines["bottom"])
    bl = _intersect_abc(abc_lines["bottom"], abc_lines["left"])

    if any(p is None for p in (tl, tr, br, bl)):
        raise RuntimeError("Degenerate intersection among dominant Hough boundary lines.")

    quad = order_quad_points(np.stack([tl, tr, br, bl], axis=0))
    return quad, polar_lines


def estimate_true_aspect_ratio(quad: np.ndarray, img_w: int, img_h: int) -> tuple[int, int, float]:
    """Recover true 3D physical aspect ratio (W/H) of a perspective-projected rectangle (Zhang's method).

    Uses vanishing-point orthogonality centered at principal point `(img_w/2, img_h/2)` to estimate
    focal length `f^2` and undo perspective foreshortening. Falls back to max edge lengths if parallel.
    """
    tl, tr, br, bl = order_quad_points(quad)

    w_app = max(float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl)))
    h_app = max(float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr)))
    ar_apparent = w_app / max(1.0, h_app)

    u0, v0 = img_w / 2.0, img_h / 2.0
    m1 = np.array([tl[0] - u0, tl[1] - v0, 1.0], dtype=np.float64)
    m2 = np.array([tr[0] - u0, tr[1] - v0, 1.0], dtype=np.float64)
    m3 = np.array([bl[0] - u0, bl[1] - v0, 1.0], dtype=np.float64)
    m4 = np.array([br[0] - u0, br[1] - v0, 1.0], dtype=np.float64)

    denom2 = float(np.dot(np.cross(m2, m4), m3))
    denom3 = float(np.dot(np.cross(m3, m4), m2))

    ar = ar_apparent
    if abs(denom2) > 1e-6 and abs(denom3) > 1e-6:
        k2 = float(np.dot(np.cross(m1, m4), m3)) / denom2
        k3 = float(np.dot(np.cross(m1, m4), m2)) / denom3
        n2 = k2 * m2 - m1
        n3 = k3 * m3 - m1

        if abs(n2[2] * n3[2]) > 1e-7:
            f_sq = -(n2[0] * n3[0] + n2[1] * n3[1]) / (n2[2] * n3[2])
            if 1.0e4 < f_sq < 1.0e8:
                num = (n2[0] ** 2 + n2[1] ** 2) / f_sq + n2[2] ** 2
                den = (n3[0] ** 2 + n3[1] ** 2) / f_sq + n3[2] ** 2
                if num > 0 and den > 0:
                    ar = float(np.sqrt(num / den))

    # Choose crisp canonical output pixel dimensions preserving recovered physical aspect ratio
    if ar >= 1.0:
        out_w = max(680, int(round(w_app * 1.15)))
        out_h = max(300, int(round(out_w / ar)))
    else:
        out_h = max(820, int(round(h_app * 1.35)))
        out_w = max(300, int(round(out_h * ar)))

    return out_w, out_h, ar


def rectify_and_enhance(bgr: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Warp via perspective homography, divide out uneven lighting, and apply adaptive Gaussian scan look."""
    h, w = bgr.shape[:2]
    src_quad = order_quad_points(corners)
    out_w, out_h, recovered_ar = estimate_true_aspect_ratio(src_quad, w, h)

    dst_quad = np.array(
        [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src_quad, dst_quad)
    warped_bgr = cv2.warpPerspective(bgr, H, (out_w, out_h), flags=cv2.INTER_CUBIC)

    # Illumination normalization: estimate slowly-varying paper background via morphological closing + large Gaussian
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    bg_est = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, close_k)
    bg_est = cv2.GaussianBlur(bg_est, (0, 0), sigmaX=25.0, sigmaY=25.0)
    illum_norm = cv2.divide(gray, bg_est, scale=255)
    illum_norm = cv2.normalize(illum_norm, None, 0, 255, cv2.NORM_MINMAX)

    # Crisp 'CamScanner' look: blend soft adaptive Gaussian threshold with normalized grayscale edges
    denoised = cv2.GaussianBlur(illum_norm, (3, 3), 0.7)
    adapt = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=25,
        C=10,
    )
    # Subtle anti-aliased CamScanner finish (80% adaptive binary + 20% gamma-boosted normalized paper)
    boosted = np.clip((illum_norm.astype(np.float32) - 35.0) * (255.0 / 210.0), 0, 255).astype(np.uint8)
    crisp_scan = cv2.addWeighted(adapt, 0.78, boosted, 0.22, 0)
    return warped_bgr, illum_norm, crisp_scan, recovered_ar


def annotate_detection(
    bgr: np.ndarray,
    detected_corners: np.ndarray,
    gt_corners: np.ndarray | None,
    polar_lines: list[tuple[float, float]] | None,
    method: str,
) -> np.ndarray:
    """Draw detected quad, optional Hough lines, and corner markers onto input photo."""
    vis = bgr.copy()
    h, w = vis.shape[:2]

    if polar_lines:
        for rho, theta in polar_lines:
            a, b = np.cos(theta), np.sin(theta)
            x0, y0 = a * rho, b * rho
            p1 = (int(x0 + 1400 * (-b)), int(y0 + 1400 * a))
            p2 = (int(x0 - 1400 * (-b)), int(y0 - 1400 * a))
            cv2.line(vis, p1, p2, (255, 190, 40), 1, cv2.LINE_AA)

    if gt_corners is not None:
        gt_i = order_quad_points(gt_corners).astype(np.int32)
        cv2.polylines(vis, [gt_i], True, (80, 220, 80), 2, cv2.LINE_AA)

    det_i = order_quad_points(detected_corners).astype(np.int32)
    cv2.polylines(vis, [det_i], True, (40, 95, 255), 2, cv2.LINE_AA)
    labels = ["TL", "TR", "BR", "BL"]
    for pt, lbl in zip(det_i, labels):
        cv2.circle(vis, tuple(pt), 7, (30, 75, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, tuple(pt), 7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            vis,
            lbl,
            (int(np.clip(pt[0] + 10, 6, w - 42)), int(np.clip(pt[1] - 8, 20, h - 10))),
            cv2.FONT_HERSHEY_DUPLEX,
            0.55,
            (255, 245, 210),
            1,
            cv2.LINE_AA,
        )

    cv2.rectangle(vis, (12, 12), (370, 48), (22, 25, 32), -1)
    cv2.putText(vis, f"Detector: {method}", (22, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (110, 230, 255), 2, cv2.LINE_AA)
    return vis


def scan_document(bgr: np.ndarray, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run full automatic corner localization, rectification, enhancement, and metric evaluation."""
    mask = segment_document_mask(bgr)
    polar_lines: list[tuple[float, float]] | None = None

    corners = detect_corners_contour(mask)
    if corners is not None:
        method = "Contour PolyApprox"
    else:
        corners, polar_lines = detect_corners_hough_edges(mask, bgr)
        method = "Hough 4-Edge Intersect"

    warped_bgr, illum_norm, crisp_scan, recovered_ar = rectify_and_enhance(bgr, corners)

    gt_corners = None
    corner_error_px = 0.0
    aspect_ratio_acc_pct = 100.0

    if meta is not None and "gt_corners" in meta:
        gt_corners = order_quad_points(np.array(meta["gt_corners"], dtype=np.float32))
        dists = np.linalg.norm(corners - gt_corners, axis=1)
        corner_error_px = float(np.mean(dists))

        true_ar = float(meta["true_aspect_ratio"])
        rel_err = abs(recovered_ar - true_ar) / max(1e-6, true_ar)
        aspect_ratio_acc_pct = float(max(0.0, (1.0 - rel_err) * 100.0))

    annotated = annotate_detection(bgr, corners, gt_corners, polar_lines, method)
    return {
        "filename": meta["filename"] if meta else "input.png",
        "title": meta["title"] if meta else "Scanned Document",
        "method": method,
        "detected_corners": corners,
        "corner_error_px": corner_error_px,
        "recovered_ar": recovered_ar,
        "aspect_ratio_acc_pct": aspect_ratio_acc_pct,
        "annotated_bgr": annotated,
        "warped_color_bgr": warped_bgr,
        "illum_norm_gray": illum_norm,
        "crisp_scan_gray": crisp_scan,
    }
