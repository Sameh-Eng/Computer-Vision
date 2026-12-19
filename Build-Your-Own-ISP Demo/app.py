"""Interactive Gradio Web App for Build-Your-Own-ISP Demo (CSE381 Tier 2 Project #11)."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from src.pipeline import run_inspectable_isp
from src.utils import generate_bundled_raw_shots

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "assets" / "sample_input"
BUNDLES = {b.name: b for b in generate_bundled_raw_shots(SAMPLE_DIR)}
STAGE_NAMES = [
    "Stage 1: Raw 14-Bit Mosaic",
    "Stage 2: Black-Level Linear",
    "Stage 3: Malvar Demosaic",
    "Stage 4: White Balanced",
    "Stage 5: 3x3 CCM Linear",
    "Stage 6: Final sRGB Gamma",
]


def inspect_stage(shot_name: str, stage_idx: int, wb_mode: str):
    b = BUNDLES[shot_name]
    out = run_inspectable_isp(b.raw_14bit, b.gt_srgb_bgr, b.phone_jpeg_bgr, wb_mode=wb_mode)
    sname = STAGE_NAMES[stage_idx - 1]
    isp_rgb = cv2.cvtColor(out.stages_bgr[sname], cv2.COLOR_BGR2RGB)
    phone_rgb = cv2.cvtColor(b.phone_jpeg_bgr, cv2.COLOR_BGR2RGB)
    summary = (
        f"{sname} | Malvar ISP PSNR: {out.psnr_malvar_db:.2f} dB (Delta-E {out.delta_e_isp:.2f}) "
        f"vs Phone Auto-JPEG PSNR: {out.psnr_phone_jpeg_db:.2f} dB (Delta-E {out.delta_e_phone:.2f})"
    )
    return isp_rgb, phone_rgb, summary


if __name__ == "__main__":
    import gradio as gr

    with gr.Blocks(title="Build-Your-Own-ISP Interactive Demo") as demo:
        gr.Markdown("## Build-Your-Own-ISP Interactive Pipeline (14-Bit RGGB RAW -> sRGB)")
        with gr.Row():
            shot_dd = gr.Dropdown(list(BUNDLES.keys()), value=list(BUNDLES.keys())[0], label="Bundled RAW Shot")
            wb_dd = gr.Dropdown(["Daylight_Calibrated", "Gray_World", "White_Patch"], value="Daylight_Calibrated", label="White Balance")
            slider = gr.Slider(1, 6, value=6, step=1, label="ISP Pipeline Stage (1..6)")
        metrics_txt = gr.Textbox(label="Radiometric Fidelity vs. Phone Auto-JPEG")
        with gr.Row():
            isp_view = gr.Image(label="Live ISP Stage Output")
            phone_view = gr.Image(label="Phone Auto-JPEG Baseline (Stretch Goal Comparison)")
        for ctrl in (shot_dd, slider, wb_dd):
            ctrl.change(inspect_stage, [shot_dd, slider, wb_dd], [isp_view, phone_view, metrics_txt])
    demo.launch()
