# Sports Court Line Detector & Top-Down Tactical View

A broadcast sports analytics pipeline built for **CSE381 Tier 1 Project #6** that detects futsal court markings from oblique stand-camera frames, estimates the court-to-overhead planar homography, warps the broadcast image into a bird's-eye view, and projects player foot coordinates and ball positions onto a 2D coaching tactical board with spatial Voronoi pitch-control zones.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Broadcast Play Frame | Court Perimeter Corner Error | Projected Ground-Plane Player/Ball Error (`40m × 20m` Pitch) |
| :--- | :---: | :---: |
| `play_01_build_up.png` | 20.76 px | **84.6 cm** (`2.1%` of pitch length) |
| `play_02_midfield_press.png` | 33.75 px | **143.7 cm** (`3.6%` of pitch length) |
| `play_03_counter_attack.png` | 29.09 px | **205.5 cm** (`5.1%` of pitch length) |
| **3-Play Mean Summary** | **27.87 px** | **144.6 cm (`1.45 m` across `800 m²` court)** |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Masking white court lines strictly inside the convex hull of the green HSV pitch surface eliminated high-contrast stadium-stand railings that otherwise corrupt `cv2.HoughLinesP` line clustering. Because player torsos extend vertically out of the `Z = 0` ground plane, projecting the bottom foot-contact pixel `(u, v_foot)` rather than the jersey bounding-box centroid through `H` is essential to avoid systematic perspective parallax shifts on the top-down tactical diagram.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — HSV pitch convex-hull gating, white-line Canny + `HoughLinesP`, homogeneous line-intersection homography, `warpPerspective`, 2D Voronoi pitch control
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Multi-play broadcast-to-tactical `demo.gif` and 4-panel geometric summary
- *CSE381 / CSE5635 Computer Vision — MSA University*
