# Landmark & Campus Panorama Stitcher

An unordered multi-photo (`N = 4`) architectural panorama stitcher built for **CSE381 Tier 1 Project #3**. Given four shuffled overlapping photos (`~42%` overlap with realistic auto-exposure drift between shots) of an Egyptian campus courtyard, the pipeline automatically discovers the true left-to-right spatial camera sequence from pairwise SIFT RANSAC inlier graphs, anchors homography chaining to the central view to prevent peripheral perspective stretch, and applies **2-band Laplacian + distance-transform feather blending** for a seamless wide-angle mosaic.

![Demo](assets/demo.gif)

![Results](assets/result_summary.png)

## Key Result

| Metric | Measured Result |
| :--- | :--- |
| **Input Shuffled Camera Order -> Auto-Recovered Spatial Sequence** | `[2, 0, 3, 1]` -> **`[0, 1, 2, 3]` (100% exact chain, Center Anchor = View #2)** |
| **Pairwise RANSAC Inliers Along Chain** | `83/139 (59.7%)` · `82/143 (57.3%)` · `105/181 (58.0%)` |
| **Final Stitched Panorama Resolution** | **1346 × 367 px** (across 4 overlapping frames) |
| **Overlap Seam Gradient Artifact Reduction** *(vs. Naive Paste)* | **-71.2%** |

## How to Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## What I Learned

Chaining 4-view homographies sequentially from the leftmost image causes severe projective fan-out on the rightmost facade, whereas anchoring the homography graph to the central image (`H_to_anchor`) distributes projective warp symmetrically across both wings. Splitting each warped frame into a smooth Gaussian low-pass band (blended slowly across the entire overlap) and a crisp high-frequency detail band (blended sharply near mid-seam) reduced exposure-step boundary gradients by `71.2%` without ghosting fine stone arches.

## Built With

- **Python 3.14 · OpenCV (`cv2` 5.1.0) · NumPy (2.5.0)** — `SIFT_create`, Lowe ratio matching, greedy MST chain discovery, center-anchored RANSAC homographies, 2-band Laplacian feather blending
- **Pillow (12.2.0) & Matplotlib (3.11.1)** — Progressive 4-view stitching `demo.gif` and naive-vs-blended comparison
- *CSE381 / CSE5635 Computer Vision — MSA University*
