# Ring-Road Lane & Vehicle-Edge Detector

A classical, line-by-line auditable lane-marking and leading-vehicle edge detector built for **CSE381 Tier 1 Project #2** on Cairo Ring-Road-style daytime and nighttime dashcam sequences. Unlike opaque black-box CNNs, every perception decision is geometrically interpretable: median-guided adaptive Canny edge detection, trapezoidal horizon-to-bumper ROI masking, probabilistic Hough transform (`cv2.HoughLinesP`), slope-gated left/right lane separation, causal Exponential Moving Average (EMA) temporal smoothing, horizontal Sobel vehicle-bumper localization, and real-time lateral lane-departure offset warnings (`±0.38 m`).

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Driving Condition (24-Frame Clip) | Raw Hough Both-Lane Recall | EMA-Smoothed Recall | Lateral Offset MAE | Leading Vehicle Edge Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Daytime Ring-Road Clip** | 100.0% | **100.0%** | **0.099 m (9.9 cm)** | **100.0%** |
| **Nighttime Headlight / Glare Clip** | 100.0% | **100.0%** | **0.218 m (21.8 cm)** | **100.0%** |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Fixed Canny thresholds tuned on bright daytime asphalt completely miss dim dashed lane markings under nighttime sodium-lamp glare, whereas scaling `[low, high]` thresholds from the road-corridor median intensity (`[0.55·med, 1.35·med]`) preserved `100.0%` lane recall across both lighting regimes. Weighting linear `x = m·y + b` lane fits by Hough segment length and applying causal EMA smoothing stabilized perspective lane-width calibration at the bumper line, keeping lateral ego-offset accuracy within `0.099 m` (day) and `0.218 m` (night).

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — Adaptive Canny, trapezoidal ROI masking, `HoughLinesP`, length-weighted `polyfit`, EMA temporal tracking, Sobel morphological vehicle-edge detector
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Dual Day/Night synchronized HUD `demo.gif` and lateral-offset benchmark plots
- *CSE381 / CSE5635 Computer Vision — MSA University*
