# Egyptian Currency Coin Counter & Sorter

An overhead calibrated coin counting and denomination sorting pipeline built for **CSE381 Tier 1 Project #4**. From a single overhead photo containing a known `30.0 mm × 30.0 mm` calibration reference square alongside scattered Egyptian coins (`25 Piastres` holed chrome-steel, `50 Piastres` solid brass, and `1 EGP` bimetallic silver-ring / brass-core), the pipeline recovers the metric `mm/px` scale, detects circular rims via `cv2.HoughCircles`, and fuses physical millimeter diameter binning with concentric core-vs-ring HSV color/texture verification to compute exact EGP totals.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Sample Scene | Coins Detected | Calibrated Scale (`mm/px`) | Predicted vs. Exact Total |
| :--- | :---: | :---: | :---: |
| `scene_01_desk_arrangement` | **8 / 8** | `0.1677` vs `0.1680` GT | **4.75 EGP / 4.75 EGP** |
| `scene_02_mixed_change` | **11 / 11** | `0.1816` vs `0.1820` GT | **7.50 EGP / 7.50 EGP** |
| `scene_03_dense_scatter` | **14 / 14** | `0.1855` vs `0.1860` GT | **8.75 EGP / 8.75 EGP** |
| **Overall Benchmark (33 Coins)** | **F1 = 1.0000** | **Diameter MAE = 0.066 mm** | **21.00 / 21.00 EGP (100.0% Acc)** |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Pure pixel-radius binning breaks whenever camera height varies by even a few centimeters, whereas calibrating against an in-frame `30.0 mm` fiducial square locked physical diameter estimation down to `0.066 mm` MAE across different camera working distances. Adding a concentric inner-core versus outer-annulus HSV saturation check cleanly disambiguated `50 pt` solid brass (`23.0 mm`) from `1 EGP` bimetallic coins (`25.0 mm`) and `25 pt` holed steel coins (`21.0 mm`) even under slight perspective foreshortening.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — Reference contour metric calibration, Gaussian blur + `HoughCircles`, concentric core/ring HSV & luminance texture classifier
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Multi-scene coin annotation `demo.gif` and diameter/value benchmark summary
- *CSE381 / CSE5635 Computer Vision — MSA University*
