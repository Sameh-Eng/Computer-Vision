# Arabic OCR Character-Word Classifier

An Arabic document-digitization pipeline built for **CSE381 Tier 3 Project #14** uniting classical Week-14 document preprocessing (adaptive Gaussian binarization, morphological speckle filtering, horizontal-overlap **diacritic dot & hamza merging**, and **Right-to-Left** connected-component sorting) with a 3-block PyTorch `ArabicCharCNN` classifier across 12 Arabic letters (`أ ب ت ج ح د ر س ش ص ع م`) chained into an end-to-end **full-word reader** on aged archival parchment scans.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Evaluation Level | Test Benchmark Size | Measured Accuracy |
| :--- | :---: | :---: |
| **12-Class Isolated Arabic Glyph Test Split** | `300` rotated/varied test glyphs | **100.00% (`300 / 300`)** |
| **Segmented Character Accuracy on Degraded Word Strips** | `76` characters across `24` archival scans | **100.00% (`76 / 76`)** |
| **End-to-End Right-to-Left Full-Word Accuracy** *(Stretch Goal)* | `24` multi-character Arabic words (`م س ر`, `أ ح م د`, `ش م س`, etc.) | **100.00% (`24 / 24` words)** |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Naive `cv2.connectedComponentsWithStats` splits multi-part Arabic letters—separating the hamza above `أ` and the dots of `ب ت ج ش` into standalone components that wreck character order and downstream word decoding. Merging connected components whose horizontal x-intervals overlap before sorting bounding-box centroids strictly Right-to-Left (`descending x`) preserved intact diacritic topology, enabling `100.00%` end-to-end word recognition across all 24 degraded archival strips.

## Built With

- **Python 3.14 · PyTorch (2.14.0) · OpenCV (`cv2` 5.1.0) · Pillow (12.2.0)** — TrueType Arabic glyph synthesis (`tahoma.ttf`), adaptive binarization, diacritic-aware RTL connected-component segmentation, `ArabicCharCNN`
- **scikit-learn (1.9.0) & Matplotlib (3.11.1)** — 12-class Arabic confusion matrix and RTL word-decoding `demo.gif`
- *CSE381 / CSE5635 Computer Vision — MSA University*
