# Automatic Document & ID Scanner

An automated CamScanner-style document and ID card rectification pipeline built for **CSE381 Tier 1 Project #1**. Given smartphone photos of pages, transcripts, or student IDs captured at steep perspective angles under uneven desk lighting, the system automatically localizes the four page corners without user clicks, applies planar homography warping (`cv2.warpPerspective`), normalizes background illumination, applies adaptive Gaussian thresholding for a crisp scanned look, and batch-exports a multi-page PDF.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Document Sample | Active Corner Detector | Mean Corner Error | Aspect-Ratio Recovery |
| :--- | :--- | :---: | :---: |
| `doc_01_invoice.png` | Contour `approxPolyDP` | **0.33 px** | **99.95%** |
| `doc_02_student_id.png` | Contour `approxPolyDP` | **0.51 px** | **99.61%** |
| `doc_03_transcript_table.png` | Contour `approxPolyDP` | **0.36 px** | **99.97%** |
| `doc_04_hard_tilt_notes.png` | **Hough 4-Edge Intersection** *(Stretch Goal)* | **0.48 px** | **99.94%** |
| **Batch Summary (4 pages)** | **Auto-Fallback (`Contour -> Hough`)** | **0.42 px** | **99.87%** (`assets/scanned_batch.pdf`) |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Relying solely on `cv2.approxPolyDP` fails whenever one document corner is occluded or washed out by desk glare, whereas intersecting the four dominant perimeter lines from `cv2.HoughLines` recovers exact sub-pixel vertices (`0.48 px` error on `doc_04_hard_tilt_notes.png`). Dividing the warped grayscale image by a large-kernel morphological/Gaussian background estimate before adaptive thresholding eliminates diagonal shadow bands that otherwise turn into dark ink blotches.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — Canny edges, contour approximation, Hough-line intersection, homography warping, illumination division, adaptive thresholding
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Multi-page `scanned_batch.pdf` export, animated pipeline `demo.gif`, and evaluation summary
- *CSE381 / CSE5635 Computer Vision — MSA University*
