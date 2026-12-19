# Medical Imaging Screening Classifier

A clinical-style retinal fundus pathology screening pipeline built for **CSE381 Tier 3 Project #18** addressing realistic `75% Normal / 25% Abnormal` medical class imbalance across four diabetic-retinopathy severity tiers (`Grade 0: Normal`, `Grade 1: Mild DR` microaneurysms, `Grade 2: Moderate DR` hemorrhages + lipid exudates, and `Grade 3: Severe DR`). Pairs a dual max/average-pooled PyTorch `RetinalScreeningCNN` trained under `3.2×` minority-weighted cross-entropy with **severity-stratified sensitivity reporting** and **Week-12 Sliding Occlusion lesion localization maps**.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Clinical Screening Metric (`240` Test Scans: `180` Normal, `60` DR) | Measured Value |
| :--- | :---: |
| **ROC-AUC & Overall Screening Accuracy** | **1.0000 ROC-AUC · 100.00% Accuracy** |
| **Sensitivity (Recall) · Specificity · Precision · F1-Score** | **100.00% · 100.00% · 100.00% · 100.00%** |
| **Severity-Stratified Sensitivity** *(Stretch Goal)* | `Grade 1 Mild: 100.0%` · `Grade 2 Moderate: 100.0%` · `Grade 3 Severe: 100.0%` |
| **Sliding Occlusion Interpretability (`10×10` Choroidal Patch)** | Localizes microaneurysm & bright exudate clusters without optic-disc false triggers |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Standard global average pooling washes out punctate `1–2 px` Grade-1 microaneurysms across a `64×64` fundus field, whereas concatenating global **max-pooling** alongside global average-pooling preserved peak lesion activations across all three pathology severity grades. When computing Week-12 sliding-patch occlusion maps on retinal scans, occluding with the scan's median healthy choroidal orange-red hue—rather than a black zero patch—prevented artificial high-contrast patch borders and cleanly isolated true hemorrhage/exudate clusters.

## Built With

- **Python 3.14 · PyTorch (2.14.0) · scikit-learn (1.9.0) · OpenCV (`cv2` 5.1.0)** — Dual max/avg-pooled `RetinalScreeningCNN`, minority cost-sensitive cross-entropy, severity-stratified clinical evaluation, choroidal-baseline occlusion saliency
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Confusion matrix, severity-stratified recall chart, and fundus lesion `demo.gif`
- *CSE381 / CSE5635 Computer Vision — MSA University*
