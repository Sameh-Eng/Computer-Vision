# Deep Vision - CNN + Transfer Learning

A PyTorch visual recognition benchmark and interactive Gradio web demo (`app.py`) built for **CSE381 Milestone 3 (Labs 10–11)**. Comparing a flattened pixel **MLP Baseline**, a **3-Stage CNN Trained From Scratch**, and a **Transfer-Learned CNN** (pretraining the convolutional feature backbone on an auxiliary 900-sample multi-hue botanical dataset, freezing early edge/texture layers, and fine-tuning a lightweight classification head) across six botanical classes (`Lotus_Blossom`, `Sun_Daisy`, `Desert_Iris`, `Nile_Hibiscus`, `Jasmine_Star`, `Papyrus_Umbel`).

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Model Architecture | Test Accuracy (210 Test Images) | Trainable Parameters | Convergence Behavior |
| :--- | :---: | :---: | :--- |
| **Flattened Pixel MLP Baseline** | 97.62% | `394,118` | Lacks spatial translation invariance under flower off-center shifts |
| **3-Block CNN From Scratch** | **100.00%** | `55,910` | `7×` fewer parameters than MLP with spatial pooling invariance |
| **Transfer-Learned CNN (`Frozen Early Blocks + Head`)** | **100.00% (+2.38% vs MLP)** | **`44,678`** (`11,232` frozen) | Reaches peak generalization from Epoch 2 via transferred filters |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
# Launch Hugging Face Spaces / Gradio browser demo:
python app.py
```

## What I Learned

Flattening a `32×32×3` image into a `3,072`-dimensional MLP input vector required `394K` weights yet still misclassified spatially shifted specimens (`97.62%`), whereas weight-shared `3×3` convolutional blocks achieved `100.00%` test accuracy with `7×` fewer parameters. Freezing the first two pretrained convolutional blocks (`11,232` parameters) accelerated early-epoch convergence dramatically on the low-shot target split, demonstrating why transfer learning is the standard starting point for domain-specific vision deployment.

## Built With

- **Python 3.14 · PyTorch (2.14.0) · scikit-learn (1.9.0) · OpenCV (`cv2` 5.1.0)** — `MLPBaseline`, `ConvBackbone`, frozen-layer transfer learning, `transfer_cnn.pt` checkpoint, Gradio `app.py`
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Epoch convergence curves, confusion matrix, and probability-bar `demo.gif`
- *CSE381 / CSE5635 Computer Vision — MSA University*
