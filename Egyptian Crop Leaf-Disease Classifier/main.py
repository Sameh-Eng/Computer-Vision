"""CLI entrypoint for Egyptian Crop Leaf-Disease Classifier (CSE381 Tier 3 Project #13)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.pipeline import run_leaf_disease_pipeline
from src.utils import DISEASE_CLASSES


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 74)
    print("Egyptian Crop Leaf-Disease Classifier — Classical kNN vs Transfer CNN")
    print("=" * 74)

    res = run_leaf_disease_pipeline(base_dir=BASE_DIR, seed=381)
    elapsed = time.perf_counter() - t0

    print(f"Pretext Botanical Texture Backbone Validation Acc : {res.pretext_acc * 100:6.2f}%")
    print(f"Frozen Backbone Params / Trainable Head Params    : {res.frozen_params:,} / {res.trainable_head_params:,}")
    print("-" * 74)
    print(f"Classical Baseline (HSV + GLCM + kNN) Accuracy    : {res.knn_acc * 100:6.2f}%  (Macro F1: {res.knn_f1 * 100:5.2f}%)")
    print(f"Transfer-Learned CNN (Frozen Backbone + Head) Acc : {res.cnn_acc * 100:6.2f}%  (Macro F1: {res.cnn_f1 * 100:5.2f}%)")
    print(f"Transfer Learning Accuracy Delta                  : +{res.acc_delta_pct:5.2f}%")
    print("-" * 74)
    print("Transfer-Learned CNN Per-Class Recall:")
    for idx, name in enumerate(DISEASE_CLASSES):
        row_sum = max(1, int(res.cnn_cm[idx].sum()))
        rec = 100.0 * float(res.cnn_cm[idx, idx]) / row_sum
        print(f"  - {name:<18}: {res.cnn_cm[idx, idx]:2d}/{row_sum:2d} ({rec:5.1f}%)")
    print("-" * 74)
    print(f"Saved weights   : {res.checkpoint_path}")
    print(f"Saved summary   : {res.summary_png}")
    print(f"Saved demo GIF  : {res.demo_gif}")
    print(f"Sample inputs   : {len(res.sample_paths)} images in {BASE_DIR / 'assets' / 'sample_input'}")
    print(f"Completed in    : {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
