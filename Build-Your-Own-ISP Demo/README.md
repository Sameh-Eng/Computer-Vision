# Build-Your-Own-ISP Demo

An interactive, stage-by-stage 14-bit RAW camera Image Signal Processor (ISP) and Gradio web application (`app.py`) built for **CSE381 Tier 2 Project #11**. Visitors step live through all six silicon-camera hardware stages—from raw RGGB Bayer ADU counts (`black-level 512`, `white-level 16383`) through **5×5 Malvar–He–Cutler gradient-corrected demosaicing**, configurable white balance (`Daylight`, `Gray-World`, `White-Patch`), `3×3` Color Correction Matrix (CCM) unmixing, and IEC 61966-2-1 sRGB transfer encoding—while benchmarking radiometric accuracy side-by-side against an oversharpened, S-curve compressed **Phone Auto-JPEG** baseline.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Bundled 14-Bit RAW Shot | Bilinear Demosaic PSNR | Malvar–He–Cutler ISP PSNR | Phone Auto-JPEG PSNR | CIE76 $\Delta E_{ab}$ (Our ISP vs. Phone JPEG) |
| :--- | :---: | :---: | :---: | :---: |
| `shot_01_color_resolution_chart` | 18.73 dB | **21.40 dB (+2.67 dB)** | 22.18 dB | **11.04** vs. 19.07 |
| `shot_02_cairo_sunset_arch` | 32.17 dB | **32.73 dB** | 24.25 dB | **2.89** vs. 16.84 |
| `shot_03_campus_courtyard` | 29.78 dB | **29.85 dB** | 21.76 dB | **3.10** vs. 15.42 |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
# Launch interactive stage-slider web app:
python app.py
```

## What I Learned

Replacing naive `3×3` bilinear demosaicing with Malvar–He–Cutler's `5×5` cross-channel Laplacian correction gained `+2.67 dB` PSNR on the fine resolution chart by suppressing false-color zippering along high-frequency edges. Comparing our calibrated linear CCM + sRGB pipeline against the simulated Phone Auto-JPEG revealed why consumer smartphone JPEGs look punchy yet distort true colorimetry (`Delta-E 16.84` vs. `2.89` on the sunset arch): aggressive S-curve tone mapping and unsharp halos sacrifice radiometric fidelity that scientific and computer-vision pipelines require.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — 14-bit RGGB pedestal subtraction, Malvar–He–Cutler `5×5` demosaicing, multi-mode white balance, `3×3` CCM matrix inversion, IEC sRGB transfer encoding
- **Gradio (`app.py`) · Pillow (12.2.0) · Matplotlib (3.11.1)** — Live 6-stage interactive web slider and animated `demo.gif`
- *CSE381 / CSE5635 Computer Vision — MSA University*
