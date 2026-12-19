# Smart Parking Occupancy Counter

A fixed-camera smart-city parking bay occupancy monitor built for **CSE381 Tier 2 Project #7**. From an angled overhead campus car-park view with perspective foreshortening and drifting tree/building shadows, the pipeline calibrates 12 perspective bay ROI polygons, fuses MOG2 foreground modeling with Canny/Sobel structural edge density and HSV saturation variance so stationary parked vehicles remain reliably detected, applies hysteresis temporal smoothing, and logs full-day utilization analytics.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Pipeline Variant | Per-Bay Classification Accuracy | False State Flickers (30 frames) | Notes |
| :--- | :---: | :---: | :--- |
| **MOG2 Background Subtractor Only** | 36.39% | 19 | Absorbs stationary parked cars into background model |
| **Raw Hybrid (`MOG2 + Edge Density + HSV`)** | **95.00%** | 12 | Retains static cars while rejecting flat moving shadows |
| **Temporal Hysteresis Smoothed Hybrid** | **91.94%** | **2 (-83.3% flicker)** | Eliminates transient transit/shadow toggles |
| **Daily Telemetry Stretch Goal** | **100.0% Peak @ 14:15** | — | **44.1%** 24-hour mean campus bay utilization |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Pure `MOG2` background subtraction achieved only `36.39%` occupancy accuracy because parked cars quickly adapt into the learned Gaussian background mixture, whereas pairing MOG2 motion cues with interior Canny/Sobel edge density jumped accuracy to `95.00%` while remaining invariant to smooth cast shadows moving across empty asphalt. Adding causal multi-frame hysteresis cut false bay-status flickers from `12` down to `2` (`83.3%` reduction), trading a slight 1–2 frame arrival lag for rock-solid signage stability.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — Perspective polygon ROI masking, `createBackgroundSubtractorMOG2`, Canny/Sobel edge density, temporal hysteresis filtering
- **Matplotlib (3.11.1) & Pillow (12.2.0)** — 24-hour occupancy telemetry chart and live HUD `demo.gif`
- *CSE381 / CSE5635 Computer Vision — MSA University*
