# Photogrammetric Fruit & Produce Sizer

A single-view metric produce sizing and automated export-ripeness grading tool built for **CSE381 Tier 2 Project #8**. From an angled photo of Egyptian tomatoes and dates placed on a flat inspection surface beside a `50.0 mm × 50.0 mm` black reference card, the pipeline rectifies the workplane via planar homography (`2.80 px/mm`), segments individual specimens via `Otsu + GrabCut` foreground refinement, back-projects fitted-ellipse major/minor millimeter dimensions and prolate ellipsoid volumes (`cm³`), and classifies ripeness stage (`Grade A Ripe`, `Grade B Turning`, `Unripe`) in HSV chromaticity space.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Inspection Tray | Otsu + GrabCut Seg IoU | Dimension MAE (`mm`) | Dimension MAPE (`%`) | Ripeness Grade Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| `tray_01_tomato_grading` | 89.38% | 1.36 mm | 2.64% | **3 / 3 (100%)** |
| `tray_02_egyptian_dates` | 88.73% | **0.86 mm** | **2.59%** | **4 / 4 (100%)** |
| `tray_03_mixed_harvest` | 88.31% | 1.34 mm | 3.29% | **4 / 4 (100%)** |
| **3-Tray Overall Summary (11 Specimens)** | **88.81%** | **1.19 mm** | **2.84%** | **11 / 11 (100.0%)** |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Computing a full 4-corner planar homography from the `50 × 50 mm` fiducial card—rather than a single scalar `mm/px` ratio—removed perspective foreshortening across tilted trays, keeping major/minor axis sizing accuracy within `1.19 mm` (`2.84%` MAPE). Eroding each segmented contour by `5 px` before sampling median unwrapped HSV hue avoided background-mat color bleeding and specular rim highlights, yielding `100.0%` ripeness classification across tomatoes and Egyptian dates.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — Fiducial quad homography calibration, HSV saturation Otsu + `cv2.grabCut`, `cv2.fitEllipse` metric back-projection, unwrapped HSV ripeness grading
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Before/after inspection `demo.gif` and multi-tray grading summary
- *CSE381 / CSE5635 Computer Vision — MSA University*
