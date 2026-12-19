# Pilgrim ID & Luggage-Tag Rectifier

An outdoor document-restoration pipeline built for **CSE381 Tier 2 Project #9**, designed for Hajj/Umrah crowd-logistics scenarios where pilgrim ID badges and luggage tags are photographed at steep angles under harsh split desert sunlight (`1.2×` warm amber glare on one half) and deep bluish shadow (`0.2×` luminance on the other). Using illumination-invariant `(R + G) / 2B` chromaticity segmentation to localize the four card corners (`1.10 px` error), the pipeline warps the tag via planar homography and runs a 3-stage **ISP Illumination Restorer** (Gray-World white balance, morphological illumination-envelope shadow division, and LAB-space `CLAHE` + unsharp crispness enhancement) before character recognition.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Outdoor Sample Tag | Corner Error | Sun/Shadow Asymmetry (`Before -> After`) | OCR Accuracy (`Homography Only -> +ISP`) |
| :--- | :---: | :---: | :---: |
| `tag_01_makkah_express` | **0.85 px** | `202.0 -> 19.0 ADU` | `30.6%` -> **91.7%** (`+61.1%`) |
| `tag_02_madinah_transit` | **0.85 px** | `145.0 -> 15.0 ADU` | `35.1%` -> **91.9%** (`+56.8%`) |
| `tag_03_arafat_shuttle` | **1.10 px** | `4.0 -> 6.0 ADU` | `33.3%` -> **91.7%** (`+58.4%`) |
| `tag_04_zamzam_baggage` | **1.60 px** | `1.0 -> 1.0 ADU` | `47.2%` -> **72.2%** (`+25.0%`) |
| **4-Tag Overall Summary** | **1.10 px** | **`88.0 -> 10.2 ADU` (-88.4%)** | **`36.6%` -> `86.9%` (+50.3% OCR Gain)** |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Standard grayscale Otsu or Canny corner detectors fail on split-shadow cards because the `5:1` sunlight-to-shadow step across the middle of the paper creates a stronger edge than the shadowed card perimeter itself; switching to the illumination-invariant chromaticity ratio `(R + G) / (2B + 6)` cancelled multiplicative lighting analytically and locked 4-corner localization to `1.10 px`. Dividing LAB luminance `L` by a `23×23` morphological closing envelope before applying `CLAHE` reduced background sun/shadow step asymmetry by `88.4%` (`88.0 -> 10.2 ADU`), boosting downstream character OCR accuracy by `+50.3%` (`36.6% -> 86.9%`).

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — Chromaticity-invariant quad detection, `getPerspectiveTransform`, Gray-World WB, homomorphic/morphological shadow division, LAB `CLAHE`, normalized template OCR benchmark
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — 3-stage restoration `demo.gif` and before/after OCR readability bar chart
- *CSE381 / CSE5635 Computer Vision — MSA University*
