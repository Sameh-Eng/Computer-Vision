# Automated Bubble-Sheet Exam Grader

A production-oriented Optical Mark Recognition (OMR) exam grading and psychometric item-analysis pipeline built for **CSE381 Tier 1 Project #5**. From skewed smartphone photos of 15-question (`A/B/C/D`) bubble sheets taken under uneven room illumination, the pipeline automatically detects the four corner fiducial squares, rectifies the sheet via planar homography (`cv2.getPerspectiveTransform`), applies local adaptive Gaussian thresholding, evaluates inner-disc ink fill ratios, flags multi-marked or ambiguous sheets for manual review instead of silently mis-grading them, and generates a per-question facility report.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Metric | Measured Result |
| :--- | :--- |
| **Cohort Evaluated** | **12 Photographed Student Sheets** (`180` bubble rows) |
| **Per-Question OMR Grading Accuracy** | **99.44% (`179 / 180` rows exact)** |
| **Ambiguity / Multi-Mark Safety Net** *(Stretch Goal)* | **Flagged `STU_105` multi-mark rows (`0` false alarms on clean sheets)** |
| **Cohort Mean Score & Item Facility Range** | **10.92 / 15 (`72.8%`)** · Easiest: `Q1 (100.0%)` · Hardest: `Q10 (25.0%)` |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Measuring pixel fill inside an eroded `r = 8 px` inner disc rather than the full `r = 12 px` printed bubble contour prevented thick printed ring outlines from inflating empty-bubble fill scores, pushing row-level grading accuracy to `99.44%`. Explicitly separating solid fills (`>= 50%`), partial/erased smudges (`28%–50%`), and double marks (`> 1` solid option) turns silent grading failures into auditable `REVIEW REQUIRED` flags ready for real departmental quiz deployment.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — Paper & fiducial contour filtering, 4-point homography rectification, adaptive Gaussian thresholding, inner-disc OMR scoring, psychometric facility analysis
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Side-by-side raw-vs-graded `demo.gif` and cohort score/facility charts
- *CSE381 / CSE5635 Computer Vision — MSA University*
