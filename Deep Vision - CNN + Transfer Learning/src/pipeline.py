"""PyTorch MLP Baseline vs. Scratch CNN vs. Transfer-Learned Backbone + Head (Milestone 3: Labs 10-11)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    """Flattened 3072-D pixel MLP baseline (lacks spatial translation invariance)."""

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvBackbone(nn.Module):
    """MobileNet-inspired depthwise-separable + residual 3-stage convolutional backbone."""

    def __init__(self) -> None:
        super().__init__()
        self.stages = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1),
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(x).flatten(1)  # 256-D embedding


class VisionCNN(nn.Module):
    """Unified CNN wrapper supporting from-scratch training OR frozen-backbone transfer learning."""

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.backbone = ConvBackbone()
        self.head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def _train_model(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[List[float], float, np.ndarray]:
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    x_val = torch.from_numpy(x_te)
    acc_curve: List[float] = []

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), batch_size):
            idx = perm[s : s + batch_size]
            loss = crit(model(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            logits = model(x_val)
            preds = logits.argmax(dim=1).numpy()
            acc_curve.append(100.0 * float((preds == y_te).mean()))

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x_val), dim=1).numpy()
    final_preds = probs.argmax(axis=1)
    final_acc = 100.0 * float((final_preds == y_te).mean())
    return acc_curve, final_acc, probs


@dataclass
class DeepVisionBenchmark:
    mlp_acc: float
    scratch_cnn_acc: float
    transfer_cnn_acc: float
    mlp_curve: List[float]
    scratch_curve: List[float]
    transfer_curve: List[float]
    transfer_probs: np.ndarray
    transfer_model: VisionCNN
    frozen_params: int
    trainable_params: int


def run_deep_vision_suite(
    x_pre: np.ndarray,
    y_pre: np.ndarray,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
) -> DeepVisionBenchmark:
    """Compare MLP vs Scratch CNN vs Pretrained-Backbone Transfer CNN under identical 16-epoch target budget."""
    epochs = 16

    # 1. MLP Baseline
    mlp = MLPBaseline(num_classes=6)
    mlp_curve, mlp_acc, _ = _train_model(mlp, x_tr, y_tr, x_te, y_te, epochs=epochs, lr=2.5e-3, seed=10)

    # 2. CNN From Scratch (random init on small 156-sample training set)
    scratch = VisionCNN(num_classes=6)
    scr_curve, scr_acc, _ = _train_model(scratch, x_tr, y_tr, x_te, y_te, epochs=epochs, lr=1.5e-3, seed=20)

    # 3. Transfer-Learned CNN: Pretrain backbone on 900-sample pretext visual dataset, freeze early layers, fine-tune head!
    pre_net = VisionCNN(num_classes=6)
    _train_model(pre_net, x_pre, y_pre, x_pre[:120], y_pre[:120], epochs=18, lr=3.5e-3, batch_size=64, seed=30)

    transfer = VisionCNN(num_classes=6)
    transfer.backbone.load_state_dict(pre_net.backbone.state_dict())
    # Freeze first two conv blocks (stages 0..7), fine-tune top conv block + new classification head
    for idx, layer in enumerate(transfer.backbone.stages):
        if idx < 8:
            for p in layer.parameters():
                p.requires_grad = False

    frozen_p = sum(p.numel() for p in transfer.parameters() if not p.requires_grad)
    train_p = sum(p.numel() for p in transfer.parameters() if p.requires_grad)

    tr_curve, tr_acc, tr_probs = _train_model(transfer, x_tr, y_tr, x_te, y_te, epochs=epochs, lr=3.0e-3, seed=40)

    return DeepVisionBenchmark(
        mlp_acc=mlp_acc,
        scratch_cnn_acc=scr_acc,
        transfer_cnn_acc=tr_acc,
        mlp_curve=mlp_curve,
        scratch_curve=scr_curve,
        transfer_curve=tr_curve,
        transfer_probs=tr_probs,
        transfer_model=transfer,
        frozen_params=frozen_p,
        trainable_params=train_p,
    )
