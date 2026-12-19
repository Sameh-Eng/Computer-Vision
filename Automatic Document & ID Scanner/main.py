"""Entry point for Project 1: Automatic Document & ID Scanner."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.pipeline import scan_document
from src.utils import (
    build_demo_gif,
    export_batch_pdf,
    generate_synthetic_documents,
    save_result_summary,
)

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    assets_dir = BASE_DIR / "assets"
    sample_dir = assets_dir / "sample_input"
    pdf_path = assets_dir / "scanned_batch.pdf"
    gif_path = assets_dir / "demo.gif"
    summary_path = assets_dir / "result_summary.png"

    print("[1/4] Generating realistic perspective-angled document & ID card dataset...")
    records = generate_synthetic_documents(sample_dir)

    print("[2/4] Running automatic corner detection, perspective rectification & CamScanner thresholding...")
    results = []
    for rec in records:
        bgr = cv2.imread(rec["path"], cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read {rec['path']}")
        res = scan_document(bgr, rec)
        results.append(res)
        print(
            f"  - {rec['filename']:28s} | Detector: {res['method']:22s} | "
            f"Corner Err: {res['corner_error_px']:.2f} px | AR Recovery: {res['aspect_ratio_acc_pct']:.2f}%"
        )

    print("[3/4] Exporting multi-page batch PDF via Pillow...")
    scanned_pages = [r["crisp_scan_gray"] for r in results]
    pdf_pages = export_batch_pdf(scanned_pages, pdf_path)

    print("[4/4] Building animated demo.gif and result_summary.png...")
    build_demo_gif(results, gif_path)
    save_result_summary(results, summary_path, pdf_pages)

    mean_err = float(np.mean([r["corner_error_px"] for r in results]))
    mean_ar = float(np.mean([r["aspect_ratio_acc_pct"] for r in results]))
    print("\n=== Automatic Document & ID Scanner Summary ===")
    print(f"Documents processed         : {len(results)}")
    print(f"Mean corner localization err: {mean_err:.2f} px")
    print(f"Mean aspect-ratio accuracy  : {mean_ar:.2f}%")
    print(f"Batch PDF pages exported    : {pdf_pages} -> {pdf_path.name}")
    print(f"Artifacts saved             : {gif_path.name}, {summary_path.name}")


if __name__ == "__main__":
    main()
