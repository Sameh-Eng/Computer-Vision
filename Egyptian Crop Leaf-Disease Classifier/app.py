"""Hugging Face Spaces Gradio leaf-disease diagnosis web app (with CLI dry-run fallback)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.pipeline import predict_single_leaf, run_leaf_disease_pipeline

CHECKPOINT_PATH = BASE_DIR / "assets" / "leaf_disease_cnn.pt"
SAMPLE_DIR = BASE_DIR / "assets" / "sample_input"


def ensure_checkpoint() -> Path:
    if not CHECKPOINT_PATH.exists():
        run_leaf_disease_pipeline(base_dir=BASE_DIR, seed=381)
    return CHECKPOINT_PATH


def diagnose_image(image: np.ndarray):
    """Run inference on an uploaded RGB leaf photo for Gradio or CLI testing."""
    if image is None:
        return {}, "Upload a crop leaf photo to receive an instant diagnosis.", None
    ckpt = ensure_checkpoint()
    pred_name, prob_dict, advice, overlay = predict_single_leaf(image, ckpt)
    report = f"**Predicted Diagnosis:** {pred_name}\n\n**Agronomy Recommendation:** {advice}"
    return prob_dict, report, overlay


def run_cli_self_test() -> int:
    ensure_checkpoint()
    samples = sorted(SAMPLE_DIR.glob("*.png"))
    print(f"Verified checkpoint: {CHECKPOINT_PATH} ({CHECKPOINT_PATH.stat().st_size:,} bytes)")
    for sample_path in samples:
        bgr = cv2.imread(str(sample_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        probs, report, _ = diagnose_image(rgb)
        top_cls = max(probs, key=probs.get)
        print(f"  {sample_path.name:<34} -> {top_cls:<18} ({probs[top_cls] * 100:5.1f}%)")
    return 0


def launch_gradio() -> None:
    import gradio as gr

    ensure_checkpoint()
    examples = [[str(p)] for p in sorted(SAMPLE_DIR.glob("*.png"))]

    with gr.Blocks(title="Egyptian Crop Leaf-Disease Classifier") as demo:
        gr.Markdown(
            "# Egyptian Crop Leaf-Disease Classifier\n"
            "Upload a tomato or field-crop leaf photo to classify **Healthy**, **Early Blight**, "
            "**Late Blight**, **Yellow Leaf Curl**, or **Bacterial Spot** using a Transfer-Learned PyTorch CNN."
        )
        with gr.Row():
            inp = gr.Image(type="numpy", label="Upload Leaf Photo")
            overlay_out = gr.Image(type="numpy", label="Frozen-Backbone Lesion Activation Map")
        with gr.Row():
            probs_out = gr.Label(num_top_classes=5, label="Class Probabilities")
            advice_out = gr.Markdown(label="Agronomy Diagnosis & Management")

        btn = gr.Button("Diagnose Leaf", variant="primary")
        btn.click(fn=diagnose_image, inputs=inp, outputs=[probs_out, advice_out, overlay_out])
        inp.change(fn=diagnose_image, inputs=inp, outputs=[probs_out, advice_out, overlay_out])
        if examples:
            gr.Examples(examples=examples, inputs=inp)

    demo.launch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Egyptian Crop Leaf-Disease Classifier App")
    parser.add_argument("--self-test", action="store_true", help="Verify inference on bundled sample leaves and exit.")
    args = parser.parse_args()

    if args.self_test:
        raise SystemExit(run_cli_self_test())

    try:
        import gradio  # noqa: F401
    except ImportError:
        print("Gradio is not installed in this local environment; running self-test on assets/sample_input/ instead.")
        print("To launch the web UI on Hugging Face Spaces or locally: pip install gradio && python app.py")
        raise SystemExit(run_cli_self_test())

    launch_gradio()
