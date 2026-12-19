"""Multi-marker OpenCV 5 ArUco detection, solvePnP 3D pose estimation & perspective-anchored AR info overlays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np

from .utils import DIST_ZERO, EXHIBITS, IMG_H, IMG_W, K_CAM, MARKER_SIZE_M, GalleryFrameGT, render_info_overlay_card


@dataclass
class ARFrameResult:
    annotated_bgr: np.ndarray
    detected_count: int
    expected_count: int
    reproj_errors_px: List[float]


class ARMuseumGuide:
    """Detect multiple DICT_4X4_50 markers, estimate 6-DoF pose via solvePnP, and render 3D + 2D AR overlays."""

    def __init__(self) -> None:
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, params)
        self.cards: Dict[int, np.ndarray] = {mid: render_info_overlay_card(mid) for mid in EXHIBITS}

        h = MARKER_SIZE_M * 0.5
        # ArUco corner order: TL, TR, BR, BL in marker plane (X right, Y down, Z out of wall = -Z toward camera)
        self.marker_obj_pts = np.array(
            [[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]], dtype=np.float64
        )
        # 3D floating wireframe display cube above marker face (Z = -0.07m toward viewer)
        self.cube_pts = np.array(
            [
                [-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0],
                [-h, -h, -0.07], [h, -h, -0.07], [h, h, -0.07], [-h, h, -0.07],
            ],
            dtype=np.float64,
        )
        # 3D anchor quad directly below/above marker for perspective-locked floating info placard!
        self.card_quad_3d_above = np.array(
            [[-0.145, -0.225, -0.02], [0.145, -0.225, -0.02], [0.145, -0.088, -0.02], [-0.145, -0.088, -0.02]],
            dtype=np.float64,
        )
        self.card_quad_3d_below = np.array(
            [[-0.145, 0.088, -0.02], [0.145, 0.088, -0.02], [0.145, 0.225, -0.02], [-0.145, 0.225, -0.02]],
            dtype=np.float64,
        )

    def process_frame(self, gt: GalleryFrameGT) -> ARFrameResult:
        vis = gt.frame_bgr.copy()
        gray = cv2.cvtColor(gt.frame_bgr, cv2.COLOR_BGR2GRAY)
        corners_list, ids, _ = self.detector.detectMarkers(gray)

        reproj_errs: List[float] = []
        det_cnt = 0

        if ids is not None:
            for c_arr, mid_arr in zip(corners_list, ids.ravel()):
                mid = int(mid_arr)
                if mid not in EXHIBITS:
                    continue
                det_cnt += 1
                img_pts = c_arr.reshape(4, 2).astype(np.float64)
                ok, rvec, tvec = cv2.solvePnP(
                    self.marker_obj_pts, img_pts, K_CAM, DIST_ZERO, flags=cv2.SOLVEPNP_ITERATIVE
                )

                proj_check, _ = cv2.projectPoints(self.marker_obj_pts, rvec, tvec, K_CAM, DIST_ZERO)
                err = float(np.mean(np.linalg.norm(proj_check.reshape(4, 2) - img_pts, axis=1)))
                reproj_errs.append(err)

                accent = EXHIBITS[mid]["accent"]
                # 1. Draw 3D wireframe AR showcase pillar
                c2d, _ = cv2.projectPoints(self.cube_pts, rvec, tvec, K_CAM, DIST_ZERO)
                c2d_i = np.round(c2d.reshape(8, 2)).astype(int)
                for k in range(4):
                    cv2.line(vis, tuple(c2d_i[k]), tuple(c2d_i[(k + 1) % 4]), accent, 2, cv2.LINE_AA)
                    cv2.line(vis, tuple(c2d_i[k + 4]), tuple(c2d_i[((k + 1) % 4) + 4]), accent, 2, cv2.LINE_AA)
                    cv2.line(vis, tuple(c2d_i[k]), tuple(c2d_i[k + 4]), accent, 1, cv2.LINE_AA)

                # 2. Draw 3D coordinate frame axes via OpenCV 5 `cv2.drawFrameAxes`
                cv2.drawFrameAxes(vis, K_CAM, DIST_ZERO, rvec, tvec, 0.065, 2)

                # 3. Perspective-warp floating 2D Exhibit Info Card anchored to marker's 3D pose!
                # Alternate card placement (ID 1 above, ID 0 & 2 below) so 3 simultaneous cards never overlap!
                quad3d = self.card_quad_3d_above if mid == 1 else self.card_quad_3d_below
                card_dst, _ = cv2.projectPoints(quad3d, rvec, tvec, K_CAM, DIST_ZERO)
                dst_q = card_dst.reshape(4, 2).astype(np.float32)
                card_img = self.cards[mid]
                ch, cw = card_img.shape[:2]
                src_q = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])

                H_card = cv2.getPerspectiveTransform(src_q, dst_q)
                warped_card = cv2.warpPerspective(card_img, H_card, (IMG_W, IMG_H))
                mask_card = cv2.warpPerspective(np.full((ch, cw), 255, dtype=np.uint8), H_card, (IMG_W, IMG_H))
                sel = mask_card > 127
                # Semi-transparent glassmorphism blend (86% card + 14% gallery wall)
                vis[sel] = np.clip(0.86 * warped_card[sel].astype(np.float32) + 0.14 * vis[sel].astype(np.float32), 0, 255).astype(np.uint8)

        cv2.rectangle(vis, (0, 0), (IMG_W, 34), (20, 24, 30), -1)
        mean_e = float(np.mean(reproj_errs)) if reproj_errs else 0.0
        cv2.putText(
            vis,
            f"AR Campus & Museum Tour F{gt.frame_idx:02d} | Active Markers: {det_cnt}/3 | solvePnP Reproj Err: {mean_e:.3f} px",
            (14, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (240, 245, 250),
            1,
            cv2.LINE_AA,
        )
        return ARFrameResult(vis, det_cnt, len(gt.gt_poses), reproj_errs)
