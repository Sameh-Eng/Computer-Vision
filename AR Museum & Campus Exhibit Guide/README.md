# AR Museum & Campus Exhibit Guide

A multi-marker 6-DoF Augmented Reality museum and campus tour guide built for **CSE381 Tier 2 Project #12**. Across an 18-frame handheld camera pan along a three-exhibit gallery wall, the system simultaneously detects multiple `DICT_4X4_50` planar ArUco markers (`ID 0: Rosetta Stone Replica`, `ID 1: MSA Engineering Hall`, `ID 2: Khufu Solar Boat`), solves 3D camera-to-marker pose (`rvec, tvec`) via `cv2.solvePnP`, renders 3D coordinate axes (`cv2.drawFrameAxes`) and wireframe showcase pillars, and perspective-anchors floating glassmorphism exhibit info cards onto each marker's local 3D tangent plane.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Metric | Measured Result |
| :--- | :---: |
| **Simultaneous 3-Marker Detection Recall** *(Stretch Goal)* | **100.0% (`54 / 54` marker instances across 18 frames)** |
| **Mean 4-Corner `solvePnP` 3D Pose Reprojection Error** | **0.1799 px** |
| **Real-Time CPU Rendering Throughput** | **69.3 FPS** (`720 × 440` resolution) |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Anchoring floating 2D exhibit info placards by projecting virtual 3D tangent-plane quads (`Z = -0.02 m` in front of each marker) through `cv2.projectPoints` and warping via `cv2.warpPerspective` keeps text foreshortening locked naturally to the gallery wall as the camera pans and tilts (`0.18 px` mean reprojection error). Ensuring an explicit quiet-zone white border around each `DICT_4X4_50` glyph and staggering card anchor offsets vertically (`ID 1` above, `ID 0 & 2` below) enabled collision-free simultaneous multi-exhibit AR overlays at `69.3 FPS`.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0 `aruco`) · NumPy (2.5.0)** — `ArucoDetector` (`DICT_4X4_50`), iterative 6-DoF `solvePnP`, `drawFrameAxes`, 3D wireframe projection, perspective-anchored glassmorphism card compositing
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — 18-frame AR tour `demo.gif` and pose stability telemetry plot
- *CSE381 / CSE5635 Computer Vision — MSA University*
