# Motion & Segmentation Toolkit

A quantitative motion tracking and image segmentation suite built for **CSE381 Milestone 4 (Labs 12–13)**. The repository pairs sparse pyramidal **Lucas–Kanade Optical Flow** (`cv2.calcOpticalFlowPyrLK`) and **MOG2 Morphological Foreground Tracking** on multi-lane vehicle sequences with a rigorous 4-algorithm segmentation benchmark (**Otsu Thresholding**, **LAB K-Means (`K=3`)**, **Marker-Based Watershed**, and **GrabCut GMM**) evaluated by Intersection-over-Union (**IoU**) and **Dice** coefficients across 5 unevenly illuminated multi-object scenes.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

### Motion Tracking Module (22-Frame Avenue Sequence)
- **Pyramidal Lucas–Kanade Flow:** `66.9` active tracked corners/frame · Mean vehicle displacement `13.04 px/frame`
- **MOG2 + Morphological Tripwire Counter:** `100.0%` line-crossing recall (`1 / 1` center tripwire transits)

### Lab 13 Quantitative Segmentation Benchmark (5 Multi-Object Scenes)

| Segmentation Method | Mean IoU (%) | Mean Dice (%) | Behavior Under Uneven Background Shading |
| :--- | :---: | :---: | :--- |
| **Otsu Thresholding** | 76.34% | 86.57% | Global threshold leaks into dark shaded background corners |
| **K-Means (`K=3` LAB)** | 89.00% | 92.42% | Separates chromatic objects but retains minor specular border halos |
| **Marker-Based Watershed** | **98.02%** | **99.00%** | Distance-transform seeds snap cleanly to gradient boundaries |
| **GrabCut (Iterated GMM)** | **99.82%** | **99.91%** | Graph-cut energy minimization recovers near-exact silhouettes |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Re-seeding `cv2.goodFeaturesToTrack` exclusively inside the cleaned `MOG2` foreground mask every 5 frames prevented Lucas–Kanade feature starvation as vehicles entered the scene while ignoring static sidewalk clutter. On the segmentation benchmark, uneven background illumination dragged global Otsu IoU down to `76.34%`, whereas seeding Watershed (`98.02%` IoU) and GrabCut (`99.82%` IoU) from eroded distance-transform foreground cores eliminated background illumination leakage completely.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — `calcOpticalFlowPyrLK`, `createBackgroundSubtractorMOG2`, Otsu, `cv2.kmeans`, `cv2.watershed`, `cv2.grabCut`
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Dual motion/mask `demo.gif` and IoU/Dice quantitative heatmap
- *CSE381 / CSE5635 Computer Vision — MSA University*
