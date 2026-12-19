# Multi-Exposure HDR Fusion for Harsh Desert Lighting

A computational photography High-Dynamic-Range (HDR) radiance fusion and motion de-ghosting pipeline built for **CSE381 Tier 2 Project #10**. Outdoor Egyptian heritage and desert scenes routinely span `100,000:1` luminance ratios—combining blinding solar highlights with deep temple archway shadows that clip severely in any single 8-bit exposure. This tool linearizes a 5-exposure bracket (`-2, -1, 0, +1, +2 EV`), merges log-irradiance with hat-function certainty weights, removes transient motion ghosts relative to the `0 EV` reference exposure, and tone-maps back to displayable sRGB.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Metric | Single Shot (`0 EV`) | Ghosted HDR Merge | De-Ghosted HDR *(Stretch Goal)* | Mertens Exposure Fusion |
| :--- | :---: | :---: | :---: | :---: |
| **Scene / Recovered Dynamic Range** | Clip-limited 8-bit | 23.16 stops | **9,346,560:1 (23.16 stops)** | Multi-scale pyramid |
| **Luminance Information Entropy** | 5.223 bits | 6.518 bits | **6.531 bits** | **6.780 bits** |
| **Total Clipped Pixels (Shadow + Highlight)** | **58.57%** (`47.51% + 11.06%`) | 5.54% | **5.50%** (`4.68% + 0.82%`) | 3.12% |
| **Moving-Object ROI Ghost RMSE** | — | 54.14 | **21.36 (-60.56% error)** | 38.90 |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Attempting to merge exposure brackets directly in gamma-encoded sRGB produces washed-out midtones and false color shifts; inverting the non-linear camera response curve before applying triangular hat weights (`w(z)`) is essential so saturated `255` sun pixels and noisy `0` shadow pixels receive near-zero confidence. Furthermore, gating off-reference exposure weights wherever exposure-normalized irradiance deviates sharply from the `0 EV` reference frame cleanly suppresses walking-subject ghost trails, cutting motion-ROI RMSE by `60.56%` without sacrificing static shadow recovery.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — Radiance linearization, hat-weighted Debevec-style irradiance recovery, variance-gated ghost rejection, Reinhard tone mapping & Mertens fusion
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Animated bracket-to-HDR `demo.gif` and radiance/clipping diagnostics
- *CSE381 / CSE5635 Computer Vision — MSA University*
