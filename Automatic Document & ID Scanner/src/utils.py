"""Synthetic angled document/ID dataset generator, visualization, and PDF/GIF export helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1).ravel()
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _make_wood_desk_bg(h: int, w: int, rng: np.random.Generator, variant: int = 0) -> np.ndarray:
    """Generate a realistic dark wood or slate textured desk background (BGR)."""
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]

    if variant % 2 == 0:
        # Warm dark walnut wood grain
        grain = (
            np.sin((y * 38.0 + 0.18 * np.sin(x * 9.0)) * np.pi) * 10.0
            + np.sin((y * 115.0 + 0.08 * np.cos(x * 15.0)) * np.pi) * 4.5
        )
        noise = cv2.GaussianBlur(rng.normal(0, 5.0, (h, w)).astype(np.float32), (9, 3), 2.0)
        b = np.clip(34.0 + grain * 0.6 + noise * 0.5, 15, 85)
        g = np.clip(52.0 + grain * 0.85 + noise * 0.6, 22, 105)
        r = np.clip(78.0 + grain * 1.1 + noise * 0.7, 35, 135)
    else:
        # Charcoal slate / matte desk pad texture
        fine = cv2.GaussianBlur(rng.normal(0, 7.0, (h, w)).astype(np.float32), (5, 5), 1.2)
        swirl = np.cos(x * 6.0) * np.sin(y * 6.0) * 8.0
        b = np.clip(56.0 + fine + swirl, 25, 95)
        g = np.clip(54.0 + fine + swirl, 25, 92)
        r = np.clip(50.0 + fine + swirl, 22, 88)

    bg = np.stack([b, g, r], axis=-1).astype(np.uint8)
    return bg


def _draw_flat_invoice(w: int = 620, h: int = 860) -> np.ndarray:
    """Create a realistic flat A4 invoice document (BGR)."""
    doc = np.full((h, w, 3), (244, 247, 250), dtype=np.uint8)
    # Top navy header bar
    cv2.rectangle(doc, (0, 0), (w, 105), (92, 48, 24), -1)
    cv2.putText(doc, "CAIRO OPTICS & VISION LAB", (32, 48), cv2.FONT_HERSHEY_DUPLEX, 0.92, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(doc, "EQUIPMENT PROCUREMENT INVOICE  #INV-2026-0381", (34, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (215, 232, 250), 1, cv2.LINE_AA)

    # Address / metadata block
    cv2.putText(doc, "BILL TO: CSE381 Robotics & CV Group", (34, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (30, 30, 35), 1, cv2.LINE_AA)
    cv2.putText(doc, "Building 4, Engineering Campus, New Cairo", (34, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (75, 75, 80), 1, cv2.LINE_AA)
    cv2.putText(doc, "Date: 2026-04-12   Terms: Net 30", (34, 204), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (75, 75, 80), 1, cv2.LINE_AA)

    # Table header
    cv2.rectangle(doc, (32, 238), (w - 32, 276), (218, 224, 232), -1)
    cv2.rectangle(doc, (32, 238), (w - 32, 540), (60, 60, 65), 2)
    headers = [("ITEM DESCRIPTION", 44), ("QTY", 355), ("UNIT", 425), ("TOTAL", 505)]
    for text, x_pos in headers:
        cv2.putText(doc, text, (x_pos, 263), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 25, 30), 2, cv2.LINE_AA)

    rows = [
        ("Global-Shutter USB3 Camera 5MP", "2", "$185", "$370"),
        ("12mm Low-Distortion C-Mount Lens", "2", "$95", "$190"),
        (" diffuse LED Ring Illuminator", "1", "$120", "$120"),
        ("Checkerboard Calibration Target A3", "3", "$45", "$135"),
        ("Aluminum Extrusion Mounting Rig", "1", "$210", "$210"),
    ]
    for idx, (desc, qty, unit, tot) in enumerate(rows):
        y_top = 276 + idx * 52
        cv2.line(doc, (32, y_top), (w - 32, y_top), (165, 170, 178), 1)
        cv2.putText(doc, desc, (44, y_top + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (35, 35, 42), 1, cv2.LINE_AA)
        cv2.putText(doc, qty, (365, y_top + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 35, 42), 1, cv2.LINE_AA)
        cv2.putText(doc, unit, (425, y_top + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 35, 42), 1, cv2.LINE_AA)
        cv2.putText(doc, tot, (505, y_top + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 30), 2, cv2.LINE_AA)

    for x_col in (340, 410, 492):
        cv2.line(doc, (x_col, 238), (x_col, 540), (140, 145, 152), 1)

    # Summary & stamp
    cv2.rectangle(doc, (350, 566), (w - 32, 655), (232, 237, 243), -1)
    cv2.rectangle(doc, (350, 566), (w - 32, 655), (75, 75, 85), 1)
    cv2.putText(doc, "SUBTOTAL:   $1,025.00", (366, 598), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (40, 40, 45), 1, cv2.LINE_AA)
    cv2.putText(doc, "TOTAL DUE:  $1,025.00", (366, 636), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (20, 20, 95), 2, cv2.LINE_AA)

    # Circular approval stamp + barcode
    cv2.circle(doc, (145, 650), 54, (45, 55, 175), 2, cv2.LINE_AA)
    cv2.circle(doc, (145, 650), 47, (45, 55, 175), 1, cv2.LINE_AA)
    cv2.putText(doc, "APPROVED", (104, 655), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (45, 55, 175), 2, cv2.LINE_AA)

    for bx in range(44, 300, 5):
        thickness = 2 if (bx // 5) % 3 != 0 else 1
        cv2.line(doc, (bx, 765), (bx, 818), (30, 30, 30), thickness)
    cv2.putText(doc, "*INV-2026-0381-CV*", (78, 838), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (55, 55, 55), 1, cv2.LINE_AA)
    return doc


def _draw_flat_id_card(w: int = 680, h: int = 430) -> np.ndarray:
    """Create a landscape CR80-aspect university Student ID card (BGR)."""
    card = np.full((h, w, 3), (242, 246, 249), dtype=np.uint8)
    # Accent header & bottom band
    cv2.rectangle(card, (0, 0), (w, 86), (44, 88, 34), -1)
    cv2.rectangle(card, (0, 86), (w, 94), (48, 172, 212), -1)
    cv2.rectangle(card, (0, h - 34), (w, h), (44, 88, 34), -1)

    cv2.putText(card, "FACULTY OF ENGINEERING  |  STUDENT ID", (26, 44), cv2.FONT_HERSHEY_DUPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(card, "COMPUTER & SYSTEMS ENGINEERING DEPARTMENT", (28, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (215, 242, 222), 1, cv2.LINE_AA)

    # Portrait box with stylized silhouette
    cv2.rectangle(card, (28, 118), (196, 336), (212, 222, 230), -1)
    cv2.rectangle(card, (28, 118), (196, 336), (55, 70, 60), 2)
    cv2.circle(card, (112, 194), 38, (110, 122, 134), -1, cv2.LINE_AA)
    cv2.ellipse(card, (112, 316), (62, 66), 0, 180, 360, (92, 104, 118), -1, cv2.LINE_AA)

    # ID fields
    fields = [
        ("NAME:", "NOURHAN EL-SAYED HASSAN"),
        ("STUDENT ID:", "2023-CSE-0381"),
        ("PROGRAM:", "B.Sc. Computer Engineering"),
        ("VALID THRU:", "09 / 2027"),
        ("ACCESS:", "VISION & ROBOTICS LAB 24H"),
    ]
    for idx, (label, val) in enumerate(fields):
        y_pos = 145 + idx * 42
        cv2.putText(card, label, (222, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (95, 100, 105), 1, cv2.LINE_AA)
        cv2.putText(card, val, (338, y_pos), cv2.FONT_HERSHEY_DUPLEX, 0.54, (24, 28, 32), 1, cv2.LINE_AA)

    # Pseudo-QR matrix
    qr_x, qr_y, cell = 548, 252, 8
    rng = np.random.default_rng(381)
    grid = rng.integers(0, 2, size=(12, 12))
    grid[:3, :3] = 1
    grid[-3:, :3] = 1
    grid[:3, -3:] = 1
    for r in range(12):
        for c in range(12):
            if grid[r, c]:
                cv2.rectangle(card, (qr_x + c * cell, qr_y + r * cell), (qr_x + (c + 1) * cell - 1, qr_y + (r + 1) * cell - 1), (25, 25, 25), -1)

    cv2.putText(card, "ID CARD MUST BE DISPLAYED INSIDE LAB FACILITIES", (128, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 245, 235), 1, cv2.LINE_AA)
    return card


def _draw_flat_transcript(w: int = 620, h: int = 860) -> np.ndarray:
    """Create an academic transcript table document (BGR)."""
    doc = np.full((h, w, 3), (247, 248, 244), dtype=np.uint8)
    cv2.rectangle(doc, (24, 24), (w - 24, h - 24), (70, 70, 75), 2)
    cv2.putText(doc, "OFFICIAL COURSE GRADE RECORD", (82, 76), cv2.FONT_HERSHEY_DUPLEX, 0.86, (25, 30, 68), 2, cv2.LINE_AA)
    cv2.line(doc, (48, 96), (w - 48, 96), (35, 40, 80), 2)

    cv2.putText(doc, "Student: Kareem M. Abdelrahman     Term: Spring 2026", (50, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 35, 40), 1, cv2.LINE_AA)
    cv2.putText(doc, "Standing: Senior Honours           Cumulative GPA: 3.92 / 4.00", (50, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 35, 40), 1, cv2.LINE_AA)

    # Course grid
    top = 196
    cv2.rectangle(doc, (48, top), (w - 48, top + 38), (58, 66, 98), -1)
    cv2.putText(doc, "CODE", (60, top + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(doc, "COURSE TITLE", (155, top + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(doc, "CR", (450, top + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(doc, "GRADE", (502, top + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    courses = [
        ("CSE381", "Computer Vision & Image Processing", "3", "A"),
        ("CSE372", "Embedded Autonomous Systems", "3", "A"),
        ("CSE354", "Operating Systems Kernel Design", "4", "A-"),
        ("MTH312", "Numerical Linear Algebra", "3", "A"),
        ("CSE391", "Senior Design Capstone I", "3", "A"),
        ("HUM204", "Technical Communication", "2", "A"),
    ]
    for i, (code, title, cr, gr) in enumerate(courses):
        ry = top + 38 + i * 56
        if i % 2 == 1:
            cv2.rectangle(doc, (48, ry), (w - 48, ry + 56), (233, 236, 232), -1)
        cv2.rectangle(doc, (48, ry), (w - 48, ry + 56), (150, 155, 160), 1)
        cv2.putText(doc, code, (60, ry + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 25, 30), 2, cv2.LINE_AA)
        cv2.putText(doc, title, (155, ry + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (35, 35, 40), 1, cv2.LINE_AA)
        cv2.putText(doc, cr, (456, ry + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (35, 35, 40), 1, cv2.LINE_AA)
        cv2.putText(doc, gr, (518, ry + 35), cv2.FONT_HERSHEY_DUPLEX, 0.55, (25, 60, 30), 2, cv2.LINE_AA)

    # Text paragraph + registrar signature line
    notes = [
        "REMARKS: All laboratory competencies verified with distinction.",
        "This record is digitally verifiable via the Registrar Verification Portal.",
        "Any alteration renders this transcript invalid.",
    ]
    for idx, line in enumerate(notes):
        cv2.putText(doc, line, (52, 622 + idx * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (60, 60, 66), 1, cv2.LINE_AA)

    cv2.line(doc, (355, 785), (555, 785), (40, 40, 45), 2)
    cv2.putText(doc, "University Registrar Seal", (372, 812), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (50, 50, 55), 1, cv2.LINE_AA)
    return doc


def _draw_flat_field_notes(w: int = 600, h: int = 800) -> np.ndarray:
    """Create engineering lab notes sheet (BGR)."""
    doc = np.full((h, w, 3), (242, 248, 250), dtype=np.uint8)
    # Ruled grid lines
    for y_line in range(110, h - 40, 34):
        cv2.line(doc, (36, y_line), (w - 36, y_line), (212, 224, 232), 1)
    cv2.line(doc, (78, 90), (78, h - 40), (195, 160, 165), 2)

    cv2.putText(doc, "LAB NOTEBOOK: HOMOGRAPHY CALIBRATION", (42, 66), cv2.FONT_HERSHEY_DUPLEX, 0.74, (22, 32, 48), 2, cv2.LINE_AA)
    bullets = [
        "1. Capture planar target under 35-45 deg tilt.",
        "2. Estimate 4 exterior boundary lines via Hough.",
        "3. Intersect dominant line pairs -> 4 corners.",
        "4. Solve 3x3 DLT homography H & warpPerspective.",
        "5. Divide by large-sigma Gaussian illumination.",
        "6. Adaptive Gaussian threshold -> crisp scan.",
    ]
    for i, b_txt in enumerate(bullets):
        cv2.putText(doc, b_txt, (92, 138 + i * 48), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (28, 34, 42), 1, cv2.LINE_AA)

    # Geometric diagram box
    cv2.rectangle(doc, (96, 448), (w - 64, 725), (55, 65, 80), 2)
    pts_src = np.array([[140, 675], [175, 500], [305, 520], [290, 690]], dtype=np.int32)
    cv2.polylines(doc, [pts_src], True, (30, 80, 180), 2, cv2.LINE_AA)
    cv2.rectangle(doc, (385, 495), (500, 685), (35, 130, 55), 2)
    cv2.arrowedLine(doc, (315, 595), (372, 595), (40, 40, 40), 2, tipLength=0.2)
    cv2.putText(doc, "H * x", (322, 580), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (30, 30, 35), 2, cv2.LINE_AA)
    return doc


def _project_planar_quad(
    fw: int,
    fh: int,
    canvas_w: int,
    canvas_h: int,
    pitch_deg: float,
    roll_deg: float,
    yaw_deg: float,
    tz: float,
    tx: float = 0.0,
    ty: float = 0.0,
    focal_px: float = 920.0,
) -> np.ndarray:
    """Project a physical planar rectangle (fw x fh) under a true 3D pinhole camera K[R|t]."""
    px, py, pz = np.deg2rad([pitch_deg, roll_deg, yaw_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(px), -np.sin(px)], [0, np.sin(px), np.cos(px)]], dtype=np.float64)
    ry = np.array([[np.cos(py), 0, np.sin(py)], [0, 1, 0], [-np.sin(py), 0, np.cos(py)]], dtype=np.float64)
    rz = np.array([[np.cos(pz), -np.sin(pz), 0], [np.sin(pz), np.cos(pz), 0], [0, 0, 1]], dtype=np.float64)
    R = rz @ ry @ rx

    hw, hh = fw / 2.0, fh / 2.0
    pts_3d = np.array(
        [[-hw, -hh, 0.0], [hw, -hh, 0.0], [hw, hh, 0.0], [-hw, hh, 0.0]],
        dtype=np.float64,
    )
    cam_pts = (R @ pts_3d.T).T + np.array([tx, ty, tz], dtype=np.float64)
    cx, cy = canvas_w / 2.0, canvas_h / 2.0
    u = focal_px * (cam_pts[:, 0] / cam_pts[:, 2]) + cx
    v = focal_px * (cam_pts[:, 1] / cam_pts[:, 2]) + cy
    return np.stack([u, v], axis=-1).astype(np.float32)


def generate_synthetic_documents(sample_dir: Path) -> list[dict[str, Any]]:
    """Generate 4 realistic angled document/ID photos with shadows and known GT corners."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260381)
    canvas_w, canvas_h = 960, 720

    specs = [
        {
            "filename": "doc_01_invoice.png",
            "title": "Lab Equipment Invoice",
            "flat_fn": _draw_flat_invoice,
            "flat_size": (620, 860),
            "dst_quad": _project_planar_quad(620, 860, canvas_w, canvas_h, pitch_deg=-26.0, roll_deg=14.0, yaw_deg=-6.0, tz=1380.0, tx=-15.0, ty=10.0),
            "desk_variant": 0,
            "occlude_corner": False,
        },
        {
            "filename": "doc_02_student_id.png",
            "title": "University Student ID Card",
            "flat_fn": _draw_flat_id_card,
            "flat_size": (680, 430),
            "dst_quad": _project_planar_quad(680, 430, canvas_w, canvas_h, pitch_deg=-24.0, roll_deg=-18.0, yaw_deg=7.0, tz=1080.0, tx=10.0, ty=5.0),
            "desk_variant": 1,
            "occlude_corner": False,
        },
        {
            "filename": "doc_03_transcript_table.png",
            "title": "Academic Grade Transcript",
            "flat_fn": _draw_flat_transcript,
            "flat_size": (620, 860),
            "dst_quad": _project_planar_quad(620, 860, canvas_w, canvas_h, pitch_deg=-29.0, roll_deg=-15.0, yaw_deg=9.0, tz=1410.0, tx=12.0, ty=8.0),
            "desk_variant": 0,
            "occlude_corner": False,
        },
        {
            "filename": "doc_04_hard_tilt_notes.png",
            "title": "Clipped-Corner Field Notes (Hough Fallback)",
            "flat_fn": _draw_flat_field_notes,
            "flat_size": (600, 800),
            "dst_quad": _project_planar_quad(600, 800, canvas_w, canvas_h, pitch_deg=-27.0, roll_deg=17.0, yaw_deg=-8.0, tz=1320.0, tx=-10.0, ty=8.0),
            "desk_variant": 1,
            "occlude_corner": True,  # Coaster clips 1 corner so 4-gon approx fails & Hough-edge intersection recovers true corner!
        },
    ]

    records: list[dict[str, Any]] = []
    for idx, spec in enumerate(specs):
        fw, fh = spec["flat_size"]
        flat_doc = spec["flat_fn"](fw, fh)
        src_quad = np.array([[0, 0], [fw - 1, 0], [fw - 1, fh - 1], [0, fh - 1]], dtype=np.float32)
        dst_quad = order_quad_points(spec["dst_quad"])

        bg = _make_wood_desk_bg(canvas_h, canvas_w, rng, variant=spec["desk_variant"])

        # Drop shadow on desk slightly offset from dst_quad
        shadow_mask = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        shadow_quad = (dst_quad + np.array([12.0, 16.0], dtype=np.float32)).astype(np.int32)
        cv2.fillConvexPoly(shadow_mask, shadow_quad, 0.45)
        shadow_mask = cv2.GaussianBlur(shadow_mask, (35, 35), 11.0)
        bg_float = bg.astype(np.float32) * (1.0 - shadow_mask[..., None])

        # Warp flat document onto desk
        H = cv2.getPerspectiveTransform(src_quad, dst_quad)
        warped_doc = cv2.warpPerspective(flat_doc, H, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        doc_mask = cv2.warpPerspective(
            np.full((fh, fw), 255, dtype=np.uint8), H, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR
        )
        alpha = (doc_mask.astype(np.float32) / 255.0)[..., None]
        comp = bg_float * (1.0 - alpha) + warped_doc.astype(np.float32) * alpha

        # Realistic uneven overhead illumination + diagonal desk lamp shadow across page
        yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
        if idx % 2 == 0:
            light = 0.62 + 0.46 * np.exp(-((xx - 720.0) ** 2 + (yy - 160.0) ** 2) / (2.0 * 470.0 ** 2))
            shadow_band = 1.0 - 0.24 * (1.0 / (1.0 + np.exp((xx * 0.7 + yy * 0.9 - 690.0) / 38.0)))
        else:
            light = 0.64 + 0.44 * np.exp(-((xx - 210.0) ** 2 + (yy - 180.0) ** 2) / (2.0 * 490.0 ** 2))
            shadow_band = 1.0 - 0.22 * (1.0 / (1.0 + np.exp((-xx * 0.65 + yy * 0.85 - 120.0) / 42.0)))

        illum = (light * shadow_band)[..., None]
        comp = comp * illum

        # For doc_04, place a dark circular mug/coaster overlapping the bottom-right corner
        # so the page contour becomes a non-quadrilateral (>4 vertices), proving the Hough-line
        # 4-dominant-edge intersection fallback accurately reconstructs the occluded corner!
        if spec["occlude_corner"]:
            br_x, br_y = int(dst_quad[2, 0]), int(dst_quad[2, 1])
            occ_center = (br_x + 4, br_y + 4)
            comp_u8 = np.clip(comp, 0, 255).astype(np.uint8)
            # Matte desk-colored paperweight/coaster overlapping bottom-right corner
            cv2.circle(comp_u8, occ_center, 68, (53, 51, 48), -1, cv2.LINE_AA)
            cv2.circle(comp_u8, occ_center, 60, (57, 55, 51), 2, cv2.LINE_AA)
            comp = comp_u8.astype(np.float32)

        sensor_noise = rng.normal(0.0, 2.2, comp.shape).astype(np.float32)
        final_bgr = np.clip(comp + sensor_noise, 0, 255).astype(np.uint8)

        out_path = sample_dir / spec["filename"]
        cv2.imwrite(str(out_path), final_bgr)

        records.append(
            {
                "filename": spec["filename"],
                "title": spec["title"],
                "path": str(out_path),
                "gt_corners": dst_quad.tolist(),
                "true_width": fw,
                "true_height": fh,
                "true_aspect_ratio": round(float(fw) / float(fh), 4),
            }
        )

    gt_path = sample_dir / "ground_truth.json"
    gt_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def export_batch_pdf(scanned_gray_images: list[np.ndarray], pdf_path: Path) -> int:
    """Export list of scanned document images to a single multi-page PDF via Pillow."""
    if not scanned_gray_images:
        raise ValueError("No scanned images provided for PDF export.")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    pil_pages: list[Image.Image] = []
    for img in scanned_gray_images:
        if img.ndim == 2:
            pil_img = Image.fromarray(img).convert("RGB")
        else:
            pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        pil_pages.append(pil_img)

    first, rest = pil_pages[0], pil_pages[1:]
    first.save(str(pdf_path), "PDF", resolution=150.0, save_all=True, append_images=rest)
    return len(pil_pages)


def build_demo_gif(results: list[dict[str, Any]], gif_path: Path) -> None:
    """Create an animated multi-frame GIF showing 4-stage document rectification & scanning."""
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames: list[Image.Image] = []
    panel_w, panel_h = 840, 520

    for res in results:
        orig = res["annotated_bgr"]
        warped = res["warped_color_bgr"]
        norm = cv2.cvtColor(res["illum_norm_gray"], cv2.COLOR_GRAY2BGR)
        crisp = cv2.cvtColor(res["crisp_scan_gray"], cv2.COLOR_GRAY2BGR)

        stages = [
            ("1/4 Auto Corner Detection (" + res["method"] + ")", orig),
            ("2/4 Perspective Homography Rectification", warped),
            ("3/4 Illumination Shadow Normalization", norm),
            ("4/4 Crisp Adaptive Threshold Scan", crisp),
        ]

        for stage_label, stage_bgr in stages:
            canvas = np.full((panel_h, panel_w, 3), (24, 27, 34), dtype=np.uint8)
            # Title banner
            cv2.rectangle(canvas, (0, 0), (panel_w, 56), (38, 44, 56), -1)
            cv2.putText(
                canvas,
                f"{res['title']}  |  {stage_label}",
                (20, 36),
                cv2.FONT_HERSHEY_DUPLEX,
                0.58,
                (235, 242, 250),
                1,
                cv2.LINE_AA,
            )

            # Fit stage image inside central viewport while preserving aspect ratio
            vp_w, vp_h = panel_w - 40, panel_h - 96
            ih, iw = stage_bgr.shape[:2]
            scale = min(vp_w / float(iw), vp_h / float(ih))
            nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
            resized = cv2.resize(stage_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

            x0 = 20 + (vp_w - nw) // 2
            y0 = 66 + (vp_h - nh) // 2
            canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
            cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + nw, y0 + nh), (95, 110, 130), 1)

            footer = (
                f"Mean Corner Error: {res['corner_error_px']:.2f} px   |   "
                f"Aspect Ratio Accuracy: {res['aspect_ratio_acc_pct']:.2f}%"
            )
            cv2.putText(canvas, footer, (20, panel_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 220, 175), 1, cv2.LINE_AA)

            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb).quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    frames[0].save(
        str(gif_path),
        save_all=True,
        append_images=frames[1:],
        duration=750,
        loop=0,
        optimize=True,
    )


def save_result_summary(results: list[dict[str, Any]], out_path: Path, pdf_pages: int) -> None:
    """Render high-resolution 4x4 qualitative + quantitative summary figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(results)
    fig, axes = plt.subplots(n, 4, figsize=(15.5, 3.6 * n), dpi=150)
    fig.patch.set_facecolor("#F7F9FC")

    for row, res in enumerate(results):
        ax_in, ax_rect, ax_norm, ax_scan = axes[row]

        ax_in.imshow(cv2.cvtColor(res["annotated_bgr"], cv2.COLOR_BGR2RGB))
        ax_in.set_title(
            f"{res['filename']}\n[{res['method']}] Err: {res['corner_error_px']:.2f}px",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_in.axis("off")

        ax_rect.imshow(cv2.cvtColor(res["warped_color_bgr"], cv2.COLOR_BGR2RGB))
        ax_rect.set_title(
            f"Perspective Rectified\nAR Acc: {res['aspect_ratio_acc_pct']:.2f}%",
            fontsize=9.5,
        )
        ax_rect.axis("off")

        ax_norm.imshow(res["illum_norm_gray"], cmap="gray", vmin=0, vmax=255)
        ax_norm.set_title("Illumination Normalized\n(Shadow Divided Out)", fontsize=9.5)
        ax_norm.axis("off")

        ax_scan.imshow(res["crisp_scan_gray"], cmap="gray", vmin=0, vmax=255)
        ax_scan.set_title("Crisp Adaptive Threshold\n('CamScanner' Mode)", fontsize=9.5)
        ax_scan.axis("off")

    mean_err = float(np.mean([r["corner_error_px"] for r in results]))
    mean_ar = float(np.mean([r["aspect_ratio_acc_pct"] for r in results]))
    fig.suptitle(
        f"Automatic Document & ID Scanner  |  Mean Corner Error: {mean_err:.2f} px  |  "
        f"Aspect-Ratio Recovery: {mean_ar:.2f}%  |  Batch PDF: {pdf_pages} Pages",
        fontsize=13,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
