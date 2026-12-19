# Camera & Image Pipeline Suite

A cohesive three-module *"how a camera really works"* computer vision repository built for **CSE381 Milestone 2 (Labs 5–9)** spanning spatial detection, projective lens geometry, and radiometric sensor light processing:
1. **Panorama Stitcher:** SIFT feature detection, Lowe's nearest-neighbor ratio gating (`0.72`), RANSAC planar homography estimation, and distance-transform feather blending.
2. **Phone/Planar Camera Calibration:** Sub-pixel chessboard corner localization (`cv2.cornerSubPix`) and Zhang planar calibration (`cv2.calibrateCamera`) recovering intrinsic focal length and radial distortion across 8 tilted views.
3. **12-Bit RAW Bayer Mini-ISP:** End-to-end Image Signal Processor converting linear 12-bit RGGB sensor mosaic data (`black-level 256`) through bilinear demosaicing, Gray-World white balance, and `gamma 2.2` sRGB encoding.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Pipeline Module | Key Quantitative Metric | Measured Result |
| :--- | :--- | :---: |
| **1. Panorama Stitcher** | RANSAC Inliers (`4.0 px` threshold) & Output Mosaic | **108 / 168 matches (64.3%)** · **855 × 409 px** |
| **2. Camera Calibration** | RMS Reprojection Error & Intrinsic Focal Error (`fx`) | **0.318 px RMS** · `fx = 536.6` vs `540.0` GT (**0.63% err**) |
| **3. 12-Bit RAW Mini-ISP** | Reconstructed 24-Patch Color Target PSNR & WB Gains | **25.19 dB PSNR** · Gains `(R=1.35, G=1.00, B=1.81)` |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Calibrating across diverse out-of-plane chessboard tilts broke the focal-length/depth degeneracy of Zhang's method, driving RMS reprojection error down to `0.318 px` (`0.63%` focal error) and visibly straightening barrel-distorted edges. Building the 12-bit RGGB Mini-ISP from raw mosaic counts clarified why linear-domain black-level subtraction (`256 ADU`) must precede Gray-World white balance (`R=1.35, B=1.81`): leaving the pedestal offset intact tints dark shadows magenta once channel gains and `1/2.2` gamma compression amplify the black floor.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — `SIFT_create`, RANSAC `findHomography`, `findChessboardCorners`, `calibrateCamera`, RGGB Bayer demosaicing & radiometric ISP
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — 5-stage animated `demo.gif` and calibration/ISP diagnostic plots
- *CSE381 / CSE5635 Computer Vision — MSA University*
