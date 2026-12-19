"""Shuffled 4-view Egyptian landmark / campus courtyard panorama sample generator & GIF builder."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image


def generate_shuffled_landmark_views(
    sample_dir: Path, seed: int = 21
) -> Tuple[List[np.ndarray], List[str], List[int]]:
    """Render a wide 1440x400 Egyptian campus/heritage courtyard and slice 4 shuffled overlapping views."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)
    W, H = 1440, 400
    scene = np.zeros((H, W, 3), dtype=np.uint8)

    # Warm golden-hour Cairo sky gradient
    for y in range(215):
        t = y / 215.0
        scene[y, :] = (int(225 - 75 * t), int(190 - 25 * t), int(145 + 75 * t))
    scene[215:, :] = (165, 178, 192)
    for y in range(220, H, 16):
        cv2.line(scene, (0, y), (W, y), (140, 152, 165), 1)
    for x in range(0, W, 38):
        cv2.line(scene, (x, 215), (int((x - W / 2) * 1.35 + W / 2), H), (138, 150, 162), 1)

    # Landmark wings: Left Lotus Colonnade, Central Obelisk & Dome, Right Engineering Facade
    cv2.rectangle(scene, (60, 88), (1380, 220), (156, 184, 212), -1)
    for cx in range(90, 1360, 64):
        cv2.rectangle(scene, (cx, 102), (cx + 34, 150), (62, 78, 96), -1)
        cv2.ellipse(scene, (cx + 17, 184), (17, 20), 0, 180, 360, (54, 62, 74), -1)
        cv2.rectangle(scene, (cx, 184), (cx + 34, 220), (54, 62, 74), -1)

    # Distinct macro landmarks across X so SIFT keypoints uniquely identify spatial order
    # Left dome
    cv2.ellipse(scene, (260, 88), (65, 48), 0, 180, 360, (132, 162, 194), -1)
    cv2.putText(scene, "WEST WING", (205, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (48, 60, 75), 2, cv2.LINE_AA)
    # Center-left obelisk
    pts_ob = np.array([[585, 220], [596, 36], [605, 20], [614, 36], [625, 220]], dtype=np.int32)
    cv2.fillPoly(scene, [pts_ob], (142, 168, 198))
    # Center-right clock spire
    cv2.rectangle(scene, (860, 42), (945, 220), (145, 170, 196), -1)
    cv2.circle(scene, (902, 72), 20, (242, 245, 248), -1)
    cv2.circle(scene, (902, 72), 20, (52, 62, 78), 2)
    cv2.putText(scene, "MSA PLAZA", (855, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (45, 55, 70), 2, cv2.LINE_AA)
    # Far-right palm & arch portal
    cv2.ellipse(scene, (1210, 88), (58, 42), 0, 180, 360, (125, 154, 184), -1)
    cv2.putText(scene, "EAST GATE", (1162, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (48, 60, 75), 2, cv2.LINE_AA)

    # Rich local stone & foliage micro-features
    for _ in range(700):
        px = int(rng.integers(62, 1378))
        py = int(rng.integers(75, 392))
        col = tuple(int(c) for c in rng.integers(75, 232, size=3))
        cv2.circle(scene, (px, py), int(rng.integers(1, 5)), col, -1)

    # Slice 4 overlapping 480x350 camera views (~42% overlap) + mild perspective & auto-exposure drift
    windows_x = [40, 340, 640, 920]
    exp_gains = [0.94, 1.03, 0.97, 1.06]
    ordered_views: List[np.ndarray] = []
    for k, (x0, gain) in enumerate(zip(windows_x, exp_gains)):
        src = np.float32([[x0, 22], [x0 + 480, 22], [x0 + 480, 372], [x0, 372]])
        dy = (k - 1.5) * 4.5
        dst = np.float32([[4, max(0, dy)], [476, max(0, -dy)], [474, 348 - max(0, dy)], [6, 348 - max(0, -dy)]])
        H_cam = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(scene, H_cam, (480, 350))
        exposed = np.clip(warped.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        ordered_views.append(exposed)

    # Shuffle order so pipeline must discover true left-to-right chain [0, 1, 2, 3] automatically!
    shuffle_perm = [2, 0, 3, 1]  # input_0 is true view 2, input_1 is true view 0, etc.
    shuffled_views = [ordered_views[i] for i in shuffle_perm]
    names = []
    for idx, img in enumerate(shuffled_views):
        fname = f"input_unordered_{idx + 1:02d}.png"
        cv2.imwrite(str(sample_dir / fname), img)
        names.append(fname)

    return shuffled_views, names, shuffle_perm


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 800) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = []
    for f in frames_bgr:
        resized = cv2.resize(f, (760, 360), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_frames.append(Image.fromarray(rgb).quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
