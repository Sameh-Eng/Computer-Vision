# Cairo Junction Vehicle Counter & Classifier

A smart-traffic fixed-camera junction analytics pipeline built for **CSE381 Tier 3 Project #16** (mirroring the course's multi-class traffic design scenario). Across a multi-lane Cairo intersection feed, the system combines `MOG2` background subtraction and morphological filtering for moving-object proposals, classifies cropped detections across four Egyptian road categories (`Car`, `Microbus/Bus`, `Truck`, `Motorcycle`) using a PyTorch `VehicleCropCNN`, tallies per-class crossings over a virtual tripwire, and estimates calibrated vehicle speed (`km/h`) via planar road homography (`px -> meters` at `15 FPS`).

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Evaluation Stage | Metric | Measured Value |
| :--- | :--- | :---: |
| **4-Class PyTorch `VehicleCropCNN`** | Validation Classification Accuracy | **100.00%** |
| **Virtual Tripwire Counter** | Overall Multi-Lane Line-Crossing Accuracy | **87.50% (7 / 8 vehicles)** |
| **Per-Class Crossing Tallies** | `Car` · `Microbus/Bus` · `Truck` · `Motorcycle` | `2/3` · `2/2` · `2/2` · `1/1` |
| **Homography Speed Stretch Goal** | Mean Absolute Speed Error (`15 FPS` calibrated plane) | **0.49 km/h** |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Separating localization (`MOG2` foreground blobs + morphological closing) from recognition (a lightweight `48x48` PyTorch CNN on tight bounding-box crops) enables real-time CPU execution without heavy end-to-end object detectors, though closely platooned cars in adjacent lanes can occasionally merge into one contour (`7/8` crossings). Back-projecting frame-to-frame centroid displacements through a planar 4-point road homography proved critical for speed estimation, correcting perspective foreshortening down to `0.49 km/h` MAE across near and far lanes.

## Built With

- **Python 3.14 · PyTorch (2.14.0) · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — `MOG2` foreground segmentation, morphological cleanup, 4-class `VehicleCropCNN`, centroid association, planar homography speed telemetry
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Animated junction HUD `demo.gif` and evaluation dashboard
- *CSE381 / CSE5635 Computer Vision — MSA University*
