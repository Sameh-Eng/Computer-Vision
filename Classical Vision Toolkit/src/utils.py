"""Shared synthetic scene generators, geometry helpers, and visualization utilities."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def ensure_sample_inputs(sample_dir: Path, seed: int = 42) -> dict:
    """Create deterministic synthetic scenes in assets/sample_input/ if needed."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    highway_path = sample_dir / "highway_scene.png"
    corners_path = sample_dir / "geometric_corners.png"
    corners_rot_path = sample_dir / "geometric_corners_rot30.png"
    sift_ref_path = sample_dir / "sift_reference.png"
    sift_tgt_path = sample_dir / "sift_target.png"

    # 1. Multi-lane highway scene (640x420 BGR)
    h, w = 420, 640
    highway = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = 185
    for y in range(horizon):
        t = y / max(horizon - 1, 1)
        highway[y, :] = (
            int(215 - 55 * t),
            int(165 + 45 * t),
            int(110 + 95 * t),
        )
    # Distant mountain silhouette & roadside buildings (distractors outside ROI)
    mtn = np.array(
        [[0, horizon], [90, 125], [190, 160], [310, 118], [440, 155], [560, 122], [w, horizon]],
        dtype=np.int32,
    )
    cv2.fillPoly(highway, [mtn], (105, 95, 88))
    for bx in [28, 72, 535, 582]:
        cv2.rectangle(highway, (bx, 95), (bx + 34, horizon), (75, 82, 95), -1)
        for wy in range(105, horizon - 10, 16):
            cv2.rectangle(highway, (bx + 6, wy), (bx + 13, wy + 8), (185, 215, 235), -1)
            cv2.rectangle(highway, (bx + 20, wy), (bx + 27, wy + 8), (185, 215, 235), -1)

    # Ground & asphalt trapezoid
    highway[horizon:, :] = (72, 102, 78)
    road_poly = np.array([[55, h - 1], [272, horizon], [368, horizon], [585, h - 1]], dtype=np.int32)
    cv2.fillPoly(highway, [road_poly], (58, 60, 63))

    # Add subtle asphalt grain
    noise = rng.normal(0, 5.5, size=(h - horizon, w, 1))
    highway[horizon:, :] = np.clip(highway[horizon:, :].astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Solid outer lane lines (white & yellow) + center dashed multi-lane divider
    cv2.line(highway, (95, h - 1), (284, horizon + 12), (242, 245, 245), 6, cv2.LINE_AA)
    cv2.line(highway, (545, h - 1), (356, horizon + 12), (55, 212, 248), 6, cv2.LINE_AA)
    # Inner dashed lane divider
    for seg in range(7):
        t0 = (seg / 7.0) ** 1.35
        t1 = ((seg + 0.56) / 7.0) ** 1.35
        y0 = int((horizon + 16) + t0 * (h - 1 - (horizon + 16)))
        y1 = int((horizon + 16) + t1 * (h - 1 - (horizon + 16)))
        x0 = int(320 + (y0 - horizon) * 0.015)
        x1 = int(320 + (y1 - horizon) * 0.015)
        thickness = max(2, int(2 + 4 * t1))
        cv2.line(highway, (x0, y0), (x1, y1), (236, 238, 240), thickness, cv2.LINE_AA)

    # Guardrail posts outside lane ROI to test trapezoidal filtering
    for gx in [25, 45, 595, 615]:
        cv2.line(highway, (gx, horizon + 35), (gx, h - 30), (165, 165, 172), 3, cv2.LINE_AA)
    cv2.imwrite(str(highway_path), highway)

    # 2. Geometric calibration / architectural corner test pattern (420x420 BGR)
    csz = 420
    corners_img = np.full((csz, csz, 3), 236, dtype=np.uint8)
    # Checkerboard quadrant
    sq = 34
    for r in range(5):
        for c in range(5):
            if (r + c) % 2 == 0:
                x0, y0 = 42 + c * sq, 42 + r * sq
                cv2.rectangle(corners_img, (x0, y0), (x0 + sq, y0 + sq), (34, 42, 54), -1)
    # Nested rectangles & star/polygon shapes
    cv2.rectangle(corners_img, (245, 52), (372, 182), (46, 86, 145), -1)
    cv2.rectangle(corners_img, (275, 82), (342, 152), (232, 236, 242), -1)
    poly1 = np.array([[65, 260], [185, 245], [210, 355], [125, 378], [52, 330]], dtype=np.int32)
    cv2.fillPoly(corners_img, [poly1], (52, 118, 86))
    star = np.array(
        [[308, 232], [326, 282], [378, 284], [336, 316], [352, 368],
         [308, 336], [264, 368], [280, 316], [238, 284], [290, 282]],
        dtype=np.int32,
    )
    cv2.fillPoly(corners_img, [star], (148, 56, 62))
    corners_noise = rng.normal(0, 2.5, size=corners_img.shape)
    corners_img = np.clip(corners_img.astype(np.float32) + corners_noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(corners_path), corners_img)

    center = (csz / 2.0, csz / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, 30.0, 1.0)
    corners_rot = cv2.warpAffine(
        corners_img, rot_mat, (csz, csz),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(236, 236, 236)
    )
    cv2.imwrite(str(corners_rot_path), corners_rot)

    # 3. Richly textured planar poster/facade for SIFT + known perspective warp
    sh, sw = 380, 480
    sift_ref = np.full((sh, sw, 3), 225, dtype=np.uint8)
    # Structured background grid + textured geometric motifs
    for gx in range(20, sw, 40):
        cv2.line(sift_ref, (gx, 15), (gx, sh - 15), (195, 200, 208), 1)
    for gy in range(20, sh, 40):
        cv2.line(sift_ref, (15, gy), (sw - 15, gy), (195, 200, 208), 1)
    cv2.rectangle(sift_ref, (24, 24), (sw - 24, sh - 24), (35, 52, 78), 4)

    for _ in range(38):
        pt1 = (int(rng.integers(38, sw - 70)), int(rng.integers(38, sh - 70)))
        pt2 = (pt1[0] + int(rng.integers(24, 64)), pt1[1] + int(rng.integers(24, 64)))
        col = tuple(int(c) for c in rng.integers(30, 210, size=3))
        if rng.random() < 0.55:
            cv2.rectangle(sift_ref, pt1, pt2, col, 2)
        else:
            rad = int(rng.integers(10, 28))
            cv2.circle(sift_ref, pt1, rad, col, 2, cv2.LINE_AA)
            cv2.line(sift_ref, (pt1[0] - rad, pt1[1]), (pt1[0] + rad, pt1[1]), col, 2)

    cv2.putText(sift_ref, "CSE381 VISION", (68, 128), cv2.FONT_HERSHEY_DUPLEX, 1.35, (22, 34, 58), 3, cv2.LINE_AA)
    cv2.putText(sift_ref, "SIFT BENCHMARK", (72, 298), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (132, 38, 45), 3, cv2.LINE_AA)
    # Central checkerboard medallion
    for r in range(4):
        for c in range(6):
            if (r + c) % 2 == 0:
                cv2.rectangle(
                    sift_ref,
                    (145 + c * 28, 155 + r * 24),
                    (145 + (c + 1) * 28, 155 + (r + 1) * 24),
                    (38, 44, 52),
                    -1,
                )
    tex_noise = rng.normal(0, 4.0, size=sift_ref.shape)
    sift_ref = np.clip(sift_ref.astype(np.float32) + tex_noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(sift_ref_path), sift_ref)

    # Perspective-warped target image with distracting background clutter & contrast shift
    src_quad = np.float32([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]])
    dst_quad = np.float32([[68, 42], [435, 24], [408, 342], [44, 316]])
    h_gt = cv2.getPerspectiveTransform(src_quad, dst_quad)

    clutter_bg = rng.integers(80, 175, size=(sh, sw, 3), dtype=np.uint8)
    clutter_bg = cv2.GaussianBlur(clutter_bg, (5, 5), 1.1)
    for _ in range(18):
        p0 = (int(rng.integers(0, sw)), int(rng.integers(0, sh)))
        p1 = (int(rng.integers(0, sw)), int(rng.integers(0, sh)))
        cv2.line(clutter_bg, p0, p1, (55, 70, 90), 2, cv2.LINE_AA)

    warped = cv2.warpPerspective(sift_ref, h_gt, (sw, sh))
    mask = cv2.warpPerspective(np.full((sh, sw), 255, dtype=np.uint8), h_gt, (sw, sh))
    sift_tgt = np.where(mask[..., None] > 127, np.clip(warped * 0.92 + 12, 0, 255).astype(np.uint8), clutter_bg)
    tgt_noise = rng.normal(0, 5.0, size=sift_tgt.shape)
    sift_tgt = np.clip(sift_tgt.astype(np.float32) + tgt_noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(sift_tgt_path), sift_tgt)

    return {
        "highway": highway,
        "corners": corners_img,
        "corners_rot": corners_rot,
        "rot_mat": rot_mat,
        "sift_ref": sift_ref,
        "sift_tgt": sift_tgt,
        "h_gt": h_gt,
    }


def to_rgb(bgr_img: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale OpenCV image to uint8 RGB."""
    if bgr_img.ndim == 2:
        return cv2.cvtColor(bgr_img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)


def make_banner_frame(rgb_canvas: np.ndarray, title: str, subtitle: str, size: tuple = (760, 480)) -> Image.Image:
    """Fit an RGB image into a standardized framed slide with header caption for GIF export."""
    tw, th = size
    header_h = 66
    body_h = th - header_h
    slide = np.full((th, tw, 3), 18, dtype=np.uint8)
    slide[:header_h, :] = (28, 36, 52)

    ih, iw = rgb_canvas.shape[:2]
    scale = min((tw - 24) / iw, (body_h - 20) / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = cv2.resize(rgb_canvas, (nw, nh), interpolation=cv2.INTER_AREA)
    y0 = header_h + (body_h - nh) // 2
    x0 = (tw - nw) // 2
    slide[y0:y0 + nh, x0:x0 + nw] = resized

    bgr_slide = cv2.cvtColor(slide, cv2.COLOR_RGB2BGR)
    cv2.putText(bgr_slide, title, (18, 28), cv2.FONT_HERSHEY_DUPLEX, 0.72, (245, 248, 252), 1, cv2.LINE_AA)
    cv2.putText(bgr_slide, subtitle, (18, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (168, 206, 245), 1, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(bgr_slide, cv2.COLOR_BGR2RGB))


def save_animated_gif(frames: list[Image.Image], out_path: Path, duration: int = 650) -> None:
    """Save a sequence of PIL Images as a looping animated GIF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paletted = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for f in frames]
    paletted[0].save(
        str(out_path),
        save_all=True,
        append_images=paletted[1:],
        duration=duration,
        loop=0,
        optimize=False,
    )
