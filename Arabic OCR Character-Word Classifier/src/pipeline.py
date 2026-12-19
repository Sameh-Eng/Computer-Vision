"""Classical RTL connected-component segmentation (with vertical diacritic dot merging!) + PyTorch Arabic CNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from .utils import ARABIC_CHARS, WordStripSample, normalize_char_crop


class ArabicCharCNN(nn.Module):
    """3-Block Convolutional Network classifying 32x32 normalized Arabic character & diacritic masks."""

    def __init__(self, num_classes: int = 12) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(48, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 80),
            nn.ReLU(inplace=True),
            nn.Linear(80, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def train_arabic_cnn(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, epochs: int = 16, seed: int = 42
) -> Tuple[ArabicCharCNN, float, np.ndarray]:
    torch.manual_seed(seed)
    model = ArabicCharCNN(num_classes=len(ARABIC_CHARS))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), 48):
            idx = perm[s : s + 48]
            loss = crit(model(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(x_te)).argmax(dim=1).numpy()
    acc = 100.0 * float((preds == y_te).mean())
    return model, acc, preds


def segment_arabic_word_rtl(word_bgr: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]], List[np.ndarray]]:
    """Binarize word strip, group vertically-aligned diacritic dots (ب ت ث ج ش أ) with main stroke body, sort RTL!"""
    gray = cv2.cvtColor(word_bgr, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    raw_boxes: List[List[int]] = []
    for i in range(1, n_lbl):
        x, y, w, h, area = stats[i]
        if area >= 8:  # Keep small diacritic dots / hamza (area ~10-30 px)!
            raw_boxes.append([int(x), int(y), int(x + w), int(y + h)])

    # Merge components whose horizontal intervals overlap (unites hamza on أ and dots on ب ت ج ش with letter body!)
    raw_boxes.sort(key=lambda b: b[0])
    merged: List[List[int]] = []
    for box in raw_boxes:
        if not merged:
            merged.append(box)
            continue
        prev = merged[-1]
        overlap_x = min(prev[2], box[2]) - max(prev[0], box[0])
        min_w = min(prev[2] - prev[0], box[2] - box[0])
        center_dx = abs(0.5 * (prev[0] + prev[2]) - 0.5 * (box[0] + box[2]))
        if overlap_x >= -2 or (min_w <= 12 and center_dx <= 11):
            prev[0] = min(prev[0], box[0])
            prev[1] = min(prev[1], box[1])
            prev[2] = max(prev[2], box[2])
            prev[3] = max(prev[3], box[3])
        else:
            merged.append(box)

    # Filter stray tiny dust specks that didn't attach to any character body, then sort Right-to-Left (descending x_center)!
    valid_boxes = [
        (b[0], b[1], b[2] - b[0], b[3] - b[1])
        for b in merged
        if (b[2] - b[0]) * (b[3] - b[1]) >= 65
    ]
    valid_boxes.sort(key=lambda b: b[0] + 0.5 * b[2], reverse=True)

    crops_32: List[np.ndarray] = []
    for x, y, w, h in valid_boxes:
        pad = 2
        patch = bw[max(0, y - pad) : min(bw.shape[0], y + h + pad), max(0, x - pad) : min(bw.shape[1], x + w + pad)]
        crops_32.append(normalize_char_crop(patch, out_size=32))

    return bw, valid_boxes, crops_32


@dataclass
class WordDecodeResult:
    annotated_bgr: np.ndarray
    pred_indices: List[int]
    exact_word_match: bool
    char_matches: int
    gt_len: int


def decode_word_strip(model: ArabicCharCNN, sample: WordStripSample) -> WordDecodeResult:
    bw, boxes_rtl, crops = segment_arabic_word_rtl(sample.paper_bgr)
    vis = sample.paper_bgr.copy()

    pred_ids: List[int] = []
    if crops:
        x_in = torch.from_numpy(np.stack([(c.astype(np.float32) / 255.0)[None, :, :] for c in crops]))
        model.eval()
        with torch.no_grad():
            logits = model(x_in)
            pred_ids = logits.argmax(dim=1).tolist()

    for order_rtl, ((x, y, w, h), pid) in enumerate(zip(boxes_rtl, pred_ids), 1):
        ok = (order_rtl - 1 < len(sample.gt_char_indices)) and (pid == sample.gt_char_indices[order_rtl - 1])
        col = (45, 175, 55) if ok else (40, 55, 225)
        cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
        roman_ch = ARABIC_CHARS[pid][1]
        cv2.putText(vis, f"#{order_rtl}:{roman_ch}", (max(2, x - 4), max(13, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

    exact = pred_ids == sample.gt_char_indices
    c_ok = sum(1 for a, b in zip(pred_ids, sample.gt_char_indices) if a == b)
    return WordDecodeResult(vis, pred_ids, exact, c_ok, len(sample.gt_char_indices))
