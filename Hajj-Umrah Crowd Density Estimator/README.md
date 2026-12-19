# Hajj-Umrah Crowd Density Estimator

An elevated-camera crowd safety and early-surge warning system built for **CSE381 Tier 3 Project #17**, directly aligned with crowd-logistics safety monitoring. The pipeline benchmarks a classical **Grid Canny Edge + Sobel/Laplacian Ridge Proxy** against a PyTorch **Dilated `CSRNet-Lite` 2D Gaussian Density Regressor** (`dilation = 2` receptive-field expansion preserving `56×80` spatial resolution), overlays calibrated `SAFE / CAUTION / OVERCROWDED` Turbo density heatmaps, and tracks the temporal inflow derivative (`dN/dt` pilgrims/sec) to trigger actionable surge alerts *before* hazardous overcrowding peaks.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Evaluation Split / Safety Metric | Classical Edge/Texture Proxy | PyTorch Dilated `CSRNet-Lite` | Improvement / Safety Lead |
| :--- | :---: | :---: | :---: |
| **Validation Split Count Error (36 Plaza Scenes)** | MAE `11.26` · RMSE `15.03` | **MAE `9.98` · RMSE `12.53`** | `-16.6%` RMSE (rejects marble tile edges) |
| **24-Frame Corridor Surge Video MAE** | `15.75` pilgrims | **`7.39` pilgrims** | **`-53.1%` count error across surge** |
| **Rate-of-Increase (`dN/dt >= +12/s`) Early Alert** *(Stretch Goal)* | — | **Triggered Frame 9 (`t = 4.5 s`)** vs. Overcrowded Frame 14 (`t = 7.0 s`) | **`2.5 s` proactive safety lead time** |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Classical Canny/Sobel edge density proxies get systematically fooled by high-contrast ornamental walkway borders and paving tile seams (`15.75` MAE on the corridor video), whereas dilated `3×3` convolutions (`dilation = 2`) distinguish head-and-shoulder clusters from linear architectural edges (`7.39` MAE). Crucially, monitoring the smoothed inflow derivative `dN/dt` raised an early bottleneck surge warning `2.5 s` (5 frames) before total occupancy crossed the critical `130`-pilgrim overcrowding threshold—demonstrating why rate-of-increase is a far more actionable crowd-control signal than instantaneous headcount alone.

## Built With

- **Python 3.14 · PyTorch (2.14.0) · OpenCV (`cv2` 5.1.0) · SciPy (1.18.0) · scikit-learn (1.9.0)** — Integral-preserving 2D Gaussian density targets, Ridge edge-density baseline, `DilatedCSRNetLite`, `dN/dt` causal surge detector
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Live dual-feed Turbo density HUD `demo.gif` and inflow rate telemetry chart
- *CSE381 / CSE5635 Computer Vision — MSA University*
