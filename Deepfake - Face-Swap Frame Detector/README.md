# Deepfake - Face-Swap Frame Detector

A digital media forensics pipeline built for **CSE381 Tier 3 Project #15** that detects face-swap manipulations at both the single-frame and multi-frame video levels while visually explaining *where* manipulation evidence resides. After YCrCb skin-chromaticity face localization, a dual-cue PyTorch `ForensicFaceCNN` fuses RGB illumination-consistency channels with fixed `3×3` high-pass Spatial Rich Model (**SRM**) residual filters to detect inner-face splice boundaries, illumination mismatches, and autoencoder upsampling artifacts—paired with **Grad-CAM** and **Week-12 Sliding Occlusion Sensitivity** interpretability heatmaps.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Evaluation Stage | Test Set Volume | Measured Score |
| :--- | :---: | :---: |
| **Frame-Level Classification Accuracy & ROC-AUC** | `112` test frames (`16` clips × `7` frames) | **100.00% Accuracy · 1.0000 ROC-AUC** |
| **Video-Level Majority-Vote Accuracy** | `16` multi-frame portrait clips (`8` Real, `8` Face-Swap) | **100.00% (`16 / 16` clips)** |
| **Forensic Interpretability** *(Stretch Goal)* | Grad-CAM (`16×16` `conv3`) + Sliding Occlusion (`12×12` patch) | Pinpoints inner-oval splice boundary & illumination seam |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Prepending a high-pass Laplacian SRM residual branch (`[-1, 2, -1; 2, -4, 2; -1, 2, -1] / 4`) alongside raw RGB channels allowed a compact 3-block CNN to immediately spot high-frequency pore-smoothing and `4×4` upsampling discontinuities inside swapped face masks without overfitting to identity features. Comparing analytical Grad-CAM gradients against black-box Week-12 sliding-patch occlusion maps confirmed that both interpretability methods converge on the inner-face splice oval where lighting direction and micro-texture diverge from the surrounding jawline.

## Built With

- **Python 3.14 · PyTorch (2.14.0) · OpenCV (`cv2` 5.1.0) · scikit-learn (1.9.0)** — YCrCb face ROI cropper, dual-branch RGB+SRM `ForensicFaceCNN`, temporal majority voting, Grad-CAM & sliding occlusion saliency
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Tri-panel forensic saliency `demo.gif` and ground-truth splice comparison
- *CSE381 / CSE5635 Computer Vision — MSA University*
