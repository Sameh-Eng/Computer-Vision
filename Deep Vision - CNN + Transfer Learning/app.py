""" ~25-Line Gradio Browser Inference Demo for Hugging Face Spaces (Milestone 3)."""

from pathlib import Path
import cv2
import numpy as np
import torch
from src.pipeline import VisionCNN
from src.utils import FLOWER_CLASSES

MODEL_PATH = Path(__file__).resolve().parent / "assets" / "transfer_cnn.pt"
model = VisionCNN(num_classes=len(FLOWER_CLASSES))
if MODEL_PATH.exists():
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()


def classify_flower(image_rgb: np.ndarray):
    resized = cv2.resize(image_rgb, (32, 32), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy((resized.astype(np.float32) / 255.0).transpose(2, 0, 1))[None]
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].numpy()
    return {FLOWER_CLASSES[i]: float(probs[i]) for i in range(len(FLOWER_CLASSES))}


if __name__ == "__main__":
    import gradio as gr
    gr.Interface(fn=classify_flower, inputs=gr.Image(type="numpy"), outputs=gr.Label(num_top_classes=3),
                 title="CSE381 Deep Vision: Transfer-Learned Flower Classifier").launch()
