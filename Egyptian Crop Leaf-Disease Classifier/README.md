# Egyptian Crop Leaf-Disease Classifier

An agricultural computer-vision diagnostic pipeline built for **CSE381 Tier 3 Project #13**, comparing a handcrafted **Classical Vision Baseline** (HSV color histograms + Gray-Level Co-occurrence Matrix texture descriptors + `k`-NN) against a **Transfer-Learned PyTorch CNN** (a 3-stage convolutional backbone pretrained on botanical texture/chromaticity primitives, frozen, and paired with a fine-tuned 5-class pathology head) across five leaf conditions: `Healthy`, `Early Blight`, `Late Blight`, `Yellow Leaf Curl`, and `Bacterial Spot`. Includes an interactive browser deployment app (`app.py`) ready for Hugging Face Spaces.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Model Pipeline | Test Accuracy | Macro F1-Score | Trainable Parameters |
| :--- | :---: | :---: | :---: |
| **Classical Baseline (`HSV Hist + GLCM Texture + kNN`)** | 61.00% | 61.56% | Non-parametric (`k=5`) |
| **Pretrained Botanical Backbone + Fine-Tuned CNN Head** | **95.50%** | **95.50%** | `111,365` head (`47,640` frozen) |
| **Transfer Learning Improvement Delta** | **+34.50%** | **+33.94%** | Pretext Val Acc: `99.15%` |

### Transfer-Learned CNN Per-Class Recall
- **Healthy:** `90.0%` (`36/40`) · **Early Blight:** `95.0%` (`38/40`) · **Late Blight:** `92.5%` (`37/40`) · **Yellow Leaf Curl:** `100.0%` (`40/40`) · **Bacterial Spot:** `100.0%` (`40/40`)

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
# Optional interactive Gradio diagnosis demo (Stretch Goal):
python app.py
```

## What I Learned

Global HSV histograms and whole-leaf GLCM statistics plateaued at `61.00%` accuracy because necrotic lesions (`Early Blight` concentric rings vs. `Bacterial Spot` punctate speckles) occupy small spatial fractions of the leaf blade and get diluted by healthy green background pixels. Freezing a pretrained multi-scale convolutional feature extractor (`47,640` params) and fine-tuning a lightweight classifier head boosted test accuracy by `+34.50%` to `95.50%`, proving that localized receptive fields capture lesion morphology far better than pooled global descriptors.

## Built With

- **Python 3.14 · PyTorch (2.14.0) · scikit-learn (1.9.0) · OpenCV (`cv2` 5.1.0)** — HSV/GLCM classical baseline, `KNeighborsClassifier`, transfer-learned CNN backbone + classification head, Hugging Face Spaces `app.py`
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Confusion matrix, baseline-vs-CNN benchmark chart, and animated diagnosis `demo.gif`
- *CSE381 / CSE5635 Computer Vision — MSA University*
