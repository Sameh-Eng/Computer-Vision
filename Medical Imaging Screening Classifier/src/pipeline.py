"""Imbalance-Aware Transfer/Cost-Sensitive PyTorch Screening CNN, Severity Stratification & Occlusion Map."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from .utils import IMG_SIZE


class RetinalScreeningCNN(nn.Module):
    """3-Block Convolutional Backbone + Max/Avg Dual-Pooling Head (preserves punctate microaneurysm peaks!)."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 20, 3, padding=1),
            nn.BatchNorm2d(20),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32
            nn.Conv2d(20, 36, 3, padding=1),
            nn.BatchNorm2d(36),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(36, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(96, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        # Concatenate global max-pool (critical for tiny 2px lesions!) + global avg-pool
        g_max = f.amax(dim=(2, 3))
        g_avg = f.mean(dim=(2, 3))
        return self.head(torch.cat([g_max, g_avg], dim=1))


@dataclass
class ScreeningMetrics:
    accuracy_pct: float
    precision_pct: float
    recall_sensitivity_pct: float
    specificity_pct: float
    f1_pct: float
    roc_auc: float
    cm: np.ndarray
    severity_recall_pct: Dict[int, float]  # Grade 1, 2, 3 sensitivity + Grade 0 specificity
    unweighted_recall_pct: float


def train_and_evaluate_screening(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    te_grades: np.ndarray,
    epochs: int = 18,
    seed: int = 42,
) -> Tuple[RetinalScreeningCNN, ScreeningMetrics]:
    """Compare naive unweighted Cross-Entropy vs. 3.2x Minority-Weighted Screening Loss under 75/25 imbalance."""
    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    xv = torch.from_numpy(x_te)

    # 1. Baseline unweighted model (shows how 75/25 class imbalance depresses clinical recall on Grade 1 Mild DR)
    torch.manual_seed(seed)
    naive = RetinalScreeningCNN()
    opt_n = torch.optim.Adam(naive.parameters(), lr=2.5e-3)
    crit_n = nn.CrossEntropyLoss()
    naive.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), 36):
            idx = perm[s : s + 36]
            loss = crit_n(naive(xt[idx]), yt[idx])
            opt_n.zero_grad(); loss.backward(); opt_n.step()
    naive.eval()
    with torch.no_grad():
        naive_preds = naive(xv).argmax(dim=1).numpy()
    unweighted_rec = 100.0 * float(recall_score(y_te, naive_preds, zero_division=0))

    # 2. Cost-sensitive minority-weighted model (w_abnormal = 3.2 vs w_normal = 1.0 -> prioritizes screening recall!)
    torch.manual_seed(seed)
    model = RetinalScreeningCNN()
    opt = torch.optim.Adam(model.parameters(), lr=2.8e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 3.2], dtype=torch.float32))
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), 36):
            idx = perm[s : s + 36]
            loss = crit(model(xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(xv), dim=1)[:, 1].numpy()
    preds = (probs >= 0.45).astype(int)

    cm = confusion_matrix(y_te, preds)
    tn, fp, fn, tp = cm.ravel()
    spec = 100.0 * float(tn) / max(1, tn + fp)
    acc = 100.0 * float((preds == y_te).mean())
    prec = 100.0 * float(precision_score(y_te, preds, zero_division=0))
    rec = 100.0 * float(recall_score(y_te, preds, zero_division=0))
    f1 = 100.0 * float(f1_score(y_te, preds, zero_division=0))
    auc = float(roc_auc_score(y_te, probs))

    # Stretch Goal: Stratify screening detection sensitivity by clinical severity grade (1=Mild, 2=Moderate, 3=Severe)
    sev_rec: Dict[int, float] = {0: spec}
    for g in (1, 2, 3):
        sel = te_grades == g
        sev_rec[g] = 100.0 * float((preds[sel] == 1).mean())

    return model, ScreeningMetrics(
        accuracy_pct=acc,
        precision_pct=prec,
        recall_sensitivity_pct=rec,
        specificity_pct=spec,
        f1_pct=f1,
        roc_auc=auc,
        cm=cm,
        severity_recall_pct=sev_rec,
        unweighted_recall_pct=unweighted_rec,
    )


def compute_lesion_occlusion_map(model: RetinalScreeningCNN, img_chw: np.ndarray) -> Tuple[float, np.ndarray]:
    """Week-12 Sliding Occlusion Map (10x10 fundus-median patch, stride 4) localizing exudate/hemorrhage cluster."""
    model.eval()
    with torch.no_grad():
        base_p = float(torch.softmax(model(torch.from_numpy(img_chw[None])), dim=1)[0, 1])

    patch_sz, stride = 10, 4
    batches, coords = [], []
    # Occlude with healthy orange-red choroidal median background so healthy vessels don't trigger false drop
    bg_rgb = np.median(img_chw[:, 20:44, 20:44], axis=(1, 2), keepdims=True)
    for y0 in range(0, IMG_SIZE - patch_sz + 1, stride):
        for x0 in range(0, IMG_SIZE - patch_sz + 1, stride):
            pert = img_chw.copy()
            pert[:, y0 : y0 + patch_sz, x0 : x0 + patch_sz] = bg_rgb
            batches.append(pert)
            coords.append((x0, y0))

    with torch.no_grad():
        occ_p = torch.softmax(model(torch.from_numpy(np.stack(batches))), dim=1)[:, 1].numpy()

    hmap = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    cnt = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    for (x0, y0), p in zip(coords, occ_p):
        hmap[y0 : y0 + patch_sz, x0 : x0 + patch_sz] += max(0.0, base_p - float(p))
        cnt[y0 : y0 + patch_sz, x0 : x0 + patch_sz] += 1.0
    hmap /= np.maximum(cnt, 1.0)
    hmap = (hmap - hmap.min()) / (hmap.max() - hmap.min() + 1e-6)
    return base_p, hmap
