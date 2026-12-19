"""3-Marker ArUco museum gallery tour video synthesizer & Exhibit metadata cards (Catalog #12)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

IMG_W = 720
IMG_H = 440
MARKER_SIZE_M = 0.14  # 14 cm physical exhibit marker square
K_CAM = np.array([[580.0, 0.0, IMG_W / 2.0], [0.0, 580.0, IMG_H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
DIST_ZERO = np.zeros((5, 1), dtype=np.float64)

EXHIBITS: Dict[int, Dict[str, object]] = {
    0: {
        "title": "ROSETTA STONE REPLICA",
        "era": "196 BCE - Ptolemaic Decree",
        "detail": "Tri-script stele: Hieroglyphic, Demotic, Greek",
        "accent": (55, 190, 245),
    },
    1: {
        "title": "MSA ENGINEERING HALL",
        "era": "Est. 1996 - 6th of October City",
        "detail": "Computer Systems & Vision Lab Showcase",
        "accent": (85, 225, 115),
    },
    2: {
        "title": "KHUFU SOLAR BOAT",
        "era": "c. 2500 BCE - Old Kingdom",
        "detail": "43.4m Lebanon Cedar Acoustic Vessel",
        "accent": (245, 160, 65),
    },
}


def render_info_overlay_card(marker_id: int) -> np.ndarray:
    """Render a crisp 260x140 exhibit info placard to be perspective-anchored beside each detected marker."""
    meta = EXHIBITS[marker_id]
    accent = meta["accent"]
    card = np.full((140, 260, 3), (24, 28, 36), dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (259, 139), accent, 3)
    cv2.rectangle(card, (3, 3), (256, 36), accent, -1)
    cv2.putText(card, str(meta["title"]), (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (18, 22, 26), 2, cv2.LINE_AA)
    cv2.putText(card, f"ID #{marker_id} | {meta['era']}", (10, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.42, accent, 1, cv2.LINE_AA)
    cv2.putText(card, str(meta["detail"]), (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (232, 236, 242), 1, cv2.LINE_AA)
    cv2.putText(card, "[3D Pose Locked via solvePnP]", (10, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 220, 170), 1, cv2.LINE_AA)
    return card


@dataclass
class GalleryFrameGT:
    frame_idx: int
    frame_bgr: np.ndarray
    gt_poses: Dict[int, Tuple[np.ndarray, np.ndarray]]  # marker_id -> (rvec, tvec)


def generate_ar_gallery_tour(sample_dir: Path, n_frames: int = 18, seed: int = 120) -> List[GalleryFrameGT]:
    """Synthesize an 18-frame moving-camera museum wall tour with 3 simultaneous planar ArUco markers."""
    rng = np.random.default_rng(seed)
    sample_dir.mkdir(parents=True, exist_ok=True)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    # Pre-render 3 physical marker plaques (200x200 px with white quiet-zone border, required by ArUco!)
    plaques: Dict[int, np.ndarray] = {}
    for mid in EXHIBITS:
        core = cv2.aruco.generateImageMarker(aruco_dict, mid, 152)
        padded = cv2.copyMakeBorder(core, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
        plaques[mid] = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)

    # 3 markers arranged horizontally along a gallery wall at X = [-0.36m, 0.00m, +0.36m], Y = [0.04m, -0.03m, 0.04m]
    wall_centers_m = {
        0: np.array([-0.35, 0.04, 0.0]),
        1: np.array([0.00, -0.04, 0.0]),
        2: np.array([0.35, 0.04, 0.0]),
    }
    # Plaque total physical width including quiet border = MARKER_SIZE_M * (200 / 152)
    plaque_half_m = 0.5 * MARKER_SIZE_M * (200.0 / 152.0)

    tour: List[GalleryFrameGT] = []
    for t in range(n_frames):
        ang = 2.0 * np.pi * (t / float(n_frames))
        # Smooth handheld camera pan + yaw/pitch tilt at Z ~ 1.05m from gallery wall
        yaw = 0.22 * np.sin(ang)
        pitch = 0.10 * np.cos(ang)
        roll = 0.04 * np.sin(2 * ang)
        rvec_wall = np.array([pitch, yaw, roll], dtype=np.float64)
        R_wall, _ = cv2.Rodrigues(rvec_wall)
        cam_tx = 0.07 * np.cos(ang)
        cam_ty = 0.03 * np.sin(ang)
        cam_tz = 1.04 + 0.06 * np.sin(ang)

        # Museum gallery wall background with warm spotlighting & wainscoting
        canvas = np.full((IMG_H, IMG_W, 3), (188, 196, 206), dtype=np.uint8)
        canvas[335:, :] = (118, 124, 134)
        cv2.line(canvas, (0, 335), (IMG_W, 335), (78, 84, 94), 3)

        gt_poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for mid, wc in wall_centers_m.items():
            # Marker center in camera coordinates: t_m = R_wall @ wc + t_wall
            tvec_m = (R_wall @ wc) + np.array([cam_tx, cam_ty, cam_tz])
            gt_poses[mid] = (rvec_wall.copy(), tvec_m.reshape(3, 1))

            # Project outer plaque corners (TL, TR, BR, BL in OpenCV image convention: X right, Y down)
            local_plaque = np.array(
                [
                    [-plaque_half_m, -plaque_half_m, 0.0],
                    [plaque_half_m, -plaque_half_m, 0.0],
                    [plaque_half_m, plaque_half_m, 0.0],
                    [-plaque_half_m, plaque_half_m, 0.0],
                ],
                dtype=np.float64,
            )
            proj_q, _ = cv2.projectPoints(local_plaque, rvec_wall, tvec_m, K_CAM, DIST_ZERO)
            dst_q = proj_q.reshape(4, 2).astype(np.float32)
            src_q = np.float32([[0, 0], [200, 0], [200, 200], [0, 200]])

            H_pl = cv2.getPerspectiveTransform(src_q, dst_q)
            warped_pl = cv2.warpPerspective(plaques[mid], H_pl, (IMG_W, IMG_H))
            mask_pl = cv2.warpPerspective(np.full((200, 200), 255, dtype=np.uint8), H_pl, (IMG_W, IMG_H))
            canvas[mask_pl > 127] = warped_pl[mask_pl > 127]

        noisy = np.clip(canvas.astype(np.float32) + rng.normal(0, 2.0, canvas.shape), 0, 255).astype(np.uint8)
        if t in (0, 5, 11):
            cv2.imwrite(str(sample_dir / f"gallery_frame_{t:02d}.png"), noisy)
        tour.append(GalleryFrameGT(t, noisy, gt_poses))

    return tour


def save_animated_gif(frames_bgr: List[np.ndarray], out_path: Path, duration_ms: int = 160) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        for f in frames_bgr
    ]
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)
