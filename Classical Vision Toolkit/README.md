# Classical Vision Toolkit

A modular classical computer vision suite uniting geometric edge-based lane perception, first-principles structure-tensor corner detection, and scale-invariant planar homography estimation under a shared geometry and visualization backbone (`src/utils.py`). Built for **CSE381 Milestone 1 (Labs 1–4)**, this toolkit demonstrates why spatial filtering, gradient covariance tensors, and descriptor ratio gating remain foundational for interpretable visual localization without learned weights.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Module | Metric | Measured Value |
| :--- | :--- | :--- |
| **Lane Detector** (`Canny + ROI + HoughLinesP`) | Non-road edge clutter rejected by trapezoidal ROI | **64.8%** |
| **Lane Detector** | Accepted lane segments & converged vanishing point | **21 / 21 segments**, VP = **(319.9, 153.7) px** |
| **From-Scratch Harris** (`R = det(M) - k·tr(M)²`) | Detected corners (Scratch vs. `cv2.cornerHarris`) | **68** vs. **62** (**85.3%** spatial agreement within 3.5 px) |
| **From-Scratch Harris** | 30° rotation repeatability (Scratch vs. OpenCV) | **87.3%** vs. **93.0%** |

### SIFT + Lowe's Ratio-Test & RANSAC Homography Ablation (`Ref: 883 kp`, `Target: 1,106 kp`)

| Lowe Ratio Threshold | Tentative Matches | RANSAC Inliers (`4.0 px`) | RANSAC Inlier Rate | Corner Reprojection Error |
| :---: | :---: | :---: | :---: | :---: |
| `0.50` | 338 | 333 | **98.5%** | 0.13 px |
| `0.65` | 404 | 382 | **94.6%** | **0.09 px** |
| `0.75` | 458 | 414 | **90.4%** | 0.11 px |
| `0.90` | 598 | 438 | **73.2%** | 0.13 px |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Implementing the Harris structure tensor `M` and 2D local non-maximum suppression from scratch revealed how Gaussian window smoothing (`sigma = 1.4`) stabilizes `det(M) - k * trace(M)^2` against pixel quantization noise, yielding 87.3% corner repeatability under a 30° affine rotation. Similarly, sweeping Lowe's nearest-neighbor distance ratio from `0.50` to `0.90` quantified the precision-recall trade-off before geometric verification: relaxing the ratio nearly doubles tentative correspondences (`338 -> 598`) while dropping RANSAC inlier purity from `98.5%` to `73.2%`, confirming why `0.65–0.75` balances match density with sub-`0.12 px` homography accuracy.

## Built With

- **Python 3.14**
- **OpenCV (`cv2` 5.1.0)** — Canny, `HoughLinesP`, `SIFT_create`, RANSAC `findHomography`
- **NumPy (2.5.0) & SciPy (1.18.0)** — Sobel convolution, Gaussian structure tensor smoothing, 2D `maximum_filter` NMS
- **Matplotlib (3.11.1) & Pillow (12.2.0)** — Multi-panel evaluation plots and animated pipeline GIF export
