"""Classical HSV+GLCM+kNN baseline vs Transfer-Learned PyTorch CNN pipeline for Egyptian crop leaf diseases."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils import (
    AGRONOMY_ADVICE,
    DISEASE_CLASSES,
    extract_classical_features,
    save_sample_inputs,
    synthesize_botanical_pretext_tile,
    synthesize_leaf_image,
)


class BotanicalConvBackbone(nn.Module):
    """Multi-scale convolutional feature extractor pretrained on botanical surface texture primitives."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 72, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(72),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.out_dim = 72 * 4 * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class TransferLeafDiseaseCNN(nn.Module):
    """Transfer-learning classifier combining a frozen pretrained backbone with a trainable disease head."""

    def __init__(self, backbone: BotanicalConvBackbone, num_classes: int = 5) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(backbone.out_dim, 96),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(96, num_classes),
        )

    def freeze_backbone(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.backbone(x)
        return self.head(fmap)


@dataclass
class ExperimentResults:
    knn_acc: float
    knn_f1: float
    knn_cm: np.ndarray
    cnn_acc: float
    cnn_f1: float
    cnn_cm: np.ndarray
    acc_delta_pct: float
    pretext_acc: float
    frozen_params: int
    trainable_head_params: int
    checkpoint_path: Path
    summary_png: Path
    demo_gif: Path
    sample_paths: List[Path]


def _images_to_tensor(images: np.ndarray, target_size: int = 64) -> torch.Tensor:
    resized = np.stack(
        [cv2.resize(im, (target_size, target_size), interpolation=cv2.INTER_AREA) for im in images],
        axis=0,
    )
    arr = resized.astype(np.float32) / 255.0
    mean = np.array([0.46, 0.51, 0.33], dtype=np.float32)[None, None, None, :]
    std = np.array([0.23, 0.22, 0.21], dtype=np.float32)[None, None, None, :]
    normed = (arr - mean) / std
    return torch.from_numpy(np.transpose(normed, (0, 3, 1, 2)))


def build_leaf_dataset(
    n_train_per_class: int = 110,
    n_test_per_class: int = 40,
    seed: int = 381,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate stratified train/test Egyptian crop leaf datasets."""
    rng = np.random.default_rng(seed)
    x_train, y_train, x_test, y_test = [], [], [], []
    for cls_idx in range(len(DISEASE_CLASSES)):
        for _ in range(n_train_per_class):
            x_train.append(synthesize_leaf_image(cls_idx, rng, size=80))
            y_train.append(cls_idx)
        for _ in range(n_test_per_class):
            x_test.append(synthesize_leaf_image(cls_idx, rng, size=80))
            y_test.append(cls_idx)

    tr_perm = rng.permutation(len(x_train))
    te_perm = rng.permutation(len(x_test))
    return (
        np.stack(x_train)[tr_perm],
        np.array(y_train, dtype=np.int64)[tr_perm],
        np.stack(x_test)[te_perm],
        np.array(y_test, dtype=np.int64)[te_perm],
    )


def pretrain_botanical_backbone(seed: int = 381) -> Tuple[BotanicalConvBackbone, float]:
    """Pretrain the CNN backbone on 6 general botanical surface texture primitives."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 17)
    tiles, labels = [], []
    for p_idx in range(6):
        for _ in range(130):
            tiles.append(synthesize_botanical_pretext_tile(p_idx, rng, size=64))
            labels.append(p_idx)

    perm = rng.permutation(len(tiles))
    x_all = _images_to_tensor(np.stack(tiles)[perm], target_size=64)
    y_all = torch.from_numpy(np.array(labels, dtype=np.int64)[perm])

    split = int(0.85 * len(x_all))
    train_ds = TensorDataset(x_all[:split], y_all[:split])
    loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    backbone = BotanicalConvBackbone()
    pretext_head = nn.Sequential(nn.Flatten(), nn.Linear(backbone.out_dim, 6))
    params = list(backbone.parameters()) + list(pretext_head.parameters())
    opt = torch.optim.AdamW(params, lr=2.5e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    backbone.train()
    pretext_head.train()
    for _ in range(12):
        for bx, by in loader:
            opt.zero_grad()
            logits = pretext_head(backbone(bx))
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()

    backbone.eval()
    pretext_head.eval()
    with torch.no_grad():
        val_preds = pretext_head(backbone(x_all[split:])).argmax(dim=1)
        pretext_acc = float((val_preds == y_all[split:]).float().mean().item())

    return backbone, pretext_acc


def train_classical_knn(
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[StandardScaler, KNeighborsClassifier]:
    """Fit Week-11 Classical Baseline: HSV color histograms + GLCM co-occurrence features + kNN."""
    feats_tr = np.stack([extract_classical_features(im) for im in x_train], axis=0)
    scaler = StandardScaler()
    feats_tr_s = scaler.fit_transform(feats_tr)
    knn = KNeighborsClassifier(n_neighbors=7, weights="distance", metric="euclidean")
    knn.fit(feats_tr_s, y_train)
    return scaler, knn


def train_transfer_cnn(
    backbone: BotanicalConvBackbone,
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 381,
) -> Tuple[TransferLeafDiseaseCNN, List[float]]:
    """Freeze pretrained botanical backbone and train ONLY the new disease classification head."""
    torch.manual_seed(seed + 99)
    model = TransferLeafDiseaseCNN(backbone=backbone, num_classes=len(DISEASE_CLASSES))
    model.freeze_backbone()

    x_tr_t = _images_to_tensor(x_train, target_size=64)
    y_tr_t = torch.from_numpy(y_train)

    # Precompute frozen backbone embeddings once -> exact equivalence & ultra-fast head convergence!
    model.backbone.eval()
    with torch.no_grad():
        fmap_train = model.backbone(x_tr_t)

    head_ds = TensorDataset(fmap_train, y_tr_t)
    loader = DataLoader(head_ds, batch_size=64, shuffle=True)

    opt = torch.optim.AdamW(model.head.parameters(), lr=3.2e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28)
    loss_fn = nn.CrossEntropyLoss()

    loss_curve: List[float] = []
    model.head.train()
    for _ in range(28):
        epoch_loss = 0.0
        n_items = 0
        for bf, by in loader:
            opt.zero_grad()
            logits = model.head(bf)
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()
            epoch_loss += float(loss.item()) * len(by)
            n_items += len(by)
        scheduler.step()
        loss_curve.append(epoch_loss / max(1, n_items))

    model.eval()
    return model, loss_curve


def compute_spatial_activation_overlay(model: TransferLeafDiseaseCNN, rgb_img: np.ndarray) -> np.ndarray:
    """Compute frozen-backbone spatial feature activation heatmap overlaid on the leaf photo."""
    model.eval()
    inp = _images_to_tensor(rgb_img[None, ...], target_size=64)
    with torch.no_grad():
        # Tap final Conv layer before AdaptiveAvgPool2d
        conv_layers = list(model.backbone.features.children())[:-1]
        sub = nn.Sequential(*conv_layers)
        act = sub(inp)[0]  # (72, 16, 16)
        energy = act.pow(2).mean(dim=0).numpy()

    energy = (energy - energy.min()) / (energy.max() - energy.min() + 1e-8)
    h, w = rgb_img.shape[:2]
    heat = cv2.resize(energy, (w, h), interpolation=cv2.INTER_CUBIC)
    heat_u8 = np.clip(heat * 255.0, 0, 255).astype(np.uint8)
    cmap_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (0.64 * rgb_img.astype(np.float32) + 0.36 * cmap_rgb.astype(np.float32)).astype(np.uint8)
    return blended


def _render_summary_png(
    x_test: np.ndarray,
    y_test: np.ndarray,
    knn_preds: np.ndarray,
    cnn_preds: np.ndarray,
    knn_acc: float,
    cnn_acc: float,
    knn_f1: float,
    cnn_f1: float,
    knn_cm: np.ndarray,
    cnn_cm: np.ndarray,
    loss_curve: List[float],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(14.5, 8.8), dpi=150)
    fig.patch.set_facecolor("#F8FAF7")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.12], hspace=0.34, wspace=0.30)

    short_names = ["Healthy", "Early\nBlight", "Late\nBlight", "Yellow\nCurl", "Bacterial\nSpot"]

    # Panel 1: Accuracy & F1 comparison bar chart
    ax1 = fig.add_subplot(gs[0, 0])
    metrics_x = np.arange(2)
    w_bar = 0.34
    b1 = ax1.bar(
        metrics_x - w_bar / 2,
        [knn_acc * 100, knn_f1 * 100],
        width=w_bar,
        color="#8D99AE",
        label="Classical HSV+GLCM+kNN",
        edgecolor="#2B2D42",
    )
    b2 = ax1.bar(
        metrics_x + w_bar / 2,
        [cnn_acc * 100, cnn_f1 * 100],
        width=w_bar,
        color="#2D6A4F",
        label="Transfer-Learned CNN",
        edgecolor="#1B4332",
    )
    ax1.set_xticks(metrics_x)
    ax1.set_xticklabels(["Test Accuracy (%)", "Macro F1 (%)"])
    ax1.set_ylim(0, 112)
    ax1.set_title(f"Classical vs Transfer CNN (+{(cnn_acc - knn_acc) * 100:.1f}% Delta)", fontweight="bold", fontsize=11)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    # Panel 2: Transfer head training convergence
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(range(1, len(loss_curve) + 1), loss_curve, color="#1B4332", linewidth=2.3, marker="o", markersize=3.5)
    ax2.set_title("Frozen-Backbone Head Fine-Tuning Loss", fontweight="bold", fontsize=11)
    ax2.set_xlabel("Epoch (Backbone Frozen)")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.grid(True, linestyle="--", alpha=0.35)

    # Panel 3: Sample strip across the 5 classes
    ax3 = fig.add_subplot(gs[0, 2])
    thumbs = []
    for cls_idx in range(len(DISEASE_CLASSES)):
        idx = int(np.where(y_test == cls_idx)[0][0])
        im = cv2.resize(x_test[idx], (84, 84), interpolation=cv2.INTER_CUBIC)
        thumbs.append(im)
    strip = np.concatenate(thumbs, axis=1)
    ax3.imshow(strip)
    ax3.set_xticks([42 + 84 * i for i in range(5)])
    ax3.set_xticklabels(short_names, fontsize=8)
    ax3.set_yticks([])
    ax3.set_title("Egyptian Crop Leaf Test Classes", fontweight="bold", fontsize=11)

    # Panel 4: Classical kNN confusion matrix
    ax4 = fig.add_subplot(gs[1, 0])
    im4 = ax4.imshow(knn_cm, cmap="Oranges")
    ax4.set_title(f"Classical Baseline Confusion (Acc: {knn_acc * 100:.1f}%)", fontweight="bold", fontsize=10.5)
    ax4.set_xticks(range(5))
    ax4.set_yticks(range(5))
    ax4.set_xticklabels(short_names, fontsize=7.5)
    ax4.set_yticklabels(short_names, fontsize=7.5)
    ax4.set_xlabel("Predicted")
    ax4.set_ylabel("Ground Truth")
    for r in range(5):
        for c in range(5):
            ax4.text(c, r, str(knn_cm[r, c]), ha="center", va="center", fontsize=8.5, fontweight="bold")
    plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

    # Panel 5: Transfer CNN confusion matrix
    ax5 = fig.add_subplot(gs[1, 1])
    im5 = ax5.imshow(cnn_cm, cmap="Greens")
    ax5.set_title(f"Transfer CNN Confusion (Acc: {cnn_acc * 100:.1f}%)", fontweight="bold", fontsize=10.5)
    ax5.set_xticks(range(5))
    ax5.set_yticks(range(5))
    ax5.set_xticklabels(short_names, fontsize=7.5)
    ax5.set_yticklabels(short_names, fontsize=7.5)
    ax5.set_xlabel("Predicted")
    ax5.set_ylabel("Ground Truth")
    for r in range(5):
        for c in range(5):
            color = "white" if cnn_cm[r, c] > cnn_cm.max() * 0.55 else "#111111"
            ax5.text(c, r, str(cnn_cm[r, c]), ha="center", va="center", fontsize=8.5, fontweight="bold", color=color)
    plt.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)

    # Panel 6: Per-class recall delta
    ax6 = fig.add_subplot(gs[1, 2])
    knn_rec = np.diag(knn_cm) / np.maximum(1, knn_cm.sum(axis=1)) * 100.0
    cnn_rec = np.diag(cnn_cm) / np.maximum(1, cnn_cm.sum(axis=1)) * 100.0
    y_pos = np.arange(5)
    ax6.barh(y_pos - 0.17, knn_rec, height=0.32, color="#ADB5BD", label="kNN Recall")
    ax6.barh(y_pos + 0.17, cnn_rec, height=0.32, color="#40916C", label="Transfer CNN Recall")
    ax6.set_yticks(y_pos)
    ax6.set_yticklabels([c.replace(" ", "\n") for c in DISEASE_CLASSES], fontsize=8)
    ax6.set_xlim(0, 112)
    ax6.set_xlabel("Per-Class Recall (%)")
    ax6.set_title("Per-Disease Recall Improvement", fontweight="bold", fontsize=10.5)
    ax6.grid(axis="x", linestyle="--", alpha=0.35)
    ax6.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "Egyptian Crop Leaf-Disease Classifier — Classical (HSV+GLCM+kNN) vs Transfer-Learned CNN",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _render_demo_gif(
    model: TransferLeafDiseaseCNN,
    scaler: StandardScaler,
    knn: KNeighborsClassifier,
    x_test: np.ndarray,
    y_test: np.ndarray,
    cnn_probs: np.ndarray,
    knn_preds: np.ndarray,
    out_gif: Path,
) -> None:
    """Create an animated multi-frame Pillow GIF walking through leaf diagnosis cases."""
    frames: List[Image.Image] = []
    # Pick 2 frames per class ( prioritizing examples where CNN fixes a kNN mistake when available)
    selected_indices: List[int] = []
    for cls_idx in range(len(DISEASE_CLASSES)):
        cls_mask = np.where(y_test == cls_idx)[0]
        cnn_wins = [i for i in cls_mask if cnn_probs[i].argmax() == cls_idx and knn_preds[i] != cls_idx]
        cnn_ok = [i for i in cls_mask if cnn_probs[i].argmax() == cls_idx]
        if cnn_wins:
            selected_indices.append(cnn_wins[0])
        elif cnn_ok:
            selected_indices.append(cnn_ok[0])
        if len(cnn_ok) > 1:
            second = next((i for i in cnn_ok if i not in selected_indices), cnn_ok[-1])
            selected_indices.append(second)

    for step_idx, idx in enumerate(selected_indices[:8]):
        rgb = x_test[idx]
        gt_cls = int(y_test[idx])
        knn_cls = int(knn_preds[idx])
        probs = cnn_probs[idx]
        cnn_cls = int(probs.argmax())
        act_overlay = compute_spatial_activation_overlay(model, rgb)

        fig = plt.figure(figsize=(8.6, 4.3), dpi=110)
        fig.patch.set_facecolor("#F4F7F4")
        gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.35], wspace=0.28)

        ax0 = fig.add_subplot(gs[0, 0])
        ax0.imshow(cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_CUBIC))
        ax0.set_title(f"Input Leaf #{step_idx + 1}\nGT: {DISEASE_CLASSES[gt_cls]}", fontsize=9.5, fontweight="bold")
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[0, 1])
        ax1.imshow(cv2.resize(act_overlay, (192, 192), interpolation=cv2.INTER_CUBIC))
        ax1.set_title("Frozen Backbone\nLesion Feature Map", fontsize=9.5, fontweight="bold")
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[0, 2])
        y_pos = np.arange(len(DISEASE_CLASSES))
        colors = ["#2D6A4F" if i == cnn_cls else "#B7E4C7" for i in range(len(DISEASE_CLASSES))]
        ax2.barh(y_pos, probs * 100.0, color=colors, edgecolor="#1B4332")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(DISEASE_CLASSES, fontsize=8)
        ax2.invert_yaxis()
        ax2.set_xlim(0, 108)
        ax2.set_xlabel("Transfer CNN Confidence (%)", fontsize=8.5)

        knn_tag = "OK" if knn_cls == gt_cls else "ERR"
        cnn_tag = "OK" if cnn_cls == gt_cls else "ERR"
        ax2.set_title(
            f"kNN: {DISEASE_CLASSES[knn_cls]} [{knn_tag}]\nCNN: {DISEASE_CLASSES[cnn_cls]} ({probs[cnn_cls]*100:.1f}%) [{cnn_tag}]",
            fontsize=8.8,
            fontweight="bold",
        )
        ax2.grid(axis="x", linestyle="--", alpha=0.35)

        fig.suptitle(
            f"Agronomy Rx: {AGRONOMY_ADVICE[DISEASE_CLASSES[cnn_cls]][:76]}...",
            fontsize=8.5,
            y=0.04,
            color="#1B4332",
        )
        fig.subplots_adjust(top=0.84, bottom=0.18, left=0.04, right=0.97)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba[:, :, :3]).convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
        plt.close(fig)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=950,
        loop=0,
        optimize=False,
    )


def run_leaf_disease_pipeline(base_dir: Path, seed: int = 381) -> ExperimentResults:
    """Execute full Classical vs Transfer-Learned CNN leaf-disease experiment and export artifacts."""
    assets_dir = base_dir / "assets"
    sample_dir = assets_dir / "sample_input"
    assets_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_test, y_test = build_leaf_dataset(
        n_train_per_class=110,
        n_test_per_class=40,
        seed=seed,
    )
    sample_paths = save_sample_inputs(x_test, y_test, sample_dir)

    # 1. Week-11 Classical Baseline: HSV Histograms + GLCM Texture + kNN
    scaler, knn = train_classical_knn(x_train, y_train)
    feats_te = scaler.transform(np.stack([extract_classical_features(im) for im in x_test], axis=0))
    knn_preds = knn.predict(feats_te)
    knn_acc = float(accuracy_score(y_test, knn_preds))
    knn_f1 = float(f1_score(y_test, knn_preds, average="macro"))
    knn_cm = confusion_matrix(y_test, knn_preds, labels=list(range(len(DISEASE_CLASSES))))

    # 2. Week-12 Transfer-Learned CNN: Pretrain Backbone -> Freeze Backbone -> Train Disease Head
    backbone, pretext_acc = pretrain_botanical_backbone(seed=seed)
    model, loss_curve = train_transfer_cnn(backbone, x_train, y_train, seed=seed)

    x_te_t = _images_to_tensor(x_test, target_size=64)
    with torch.no_grad():
        logits_te = model(x_te_t)
        cnn_probs = torch.softmax(logits_te, dim=1).numpy()
        cnn_preds = logits_te.argmax(dim=1).numpy()

    cnn_acc = float(accuracy_score(y_test, cnn_preds))
    cnn_f1 = float(f1_score(y_test, cnn_preds, average="macro"))
    cnn_cm = confusion_matrix(y_test, cnn_preds, labels=list(range(len(DISEASE_CLASSES))))
    acc_delta_pct = (cnn_acc - knn_acc) * 100.0

    frozen_params = sum(p.numel() for p in model.backbone.parameters())
    trainable_head_params = sum(p.numel() for p in model.head.parameters() if p.requires_grad)

    checkpoint_path = assets_dir / "leaf_disease_cnn.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": DISEASE_CLASSES,
            "agronomy_advice": AGRONOMY_ADVICE,
            "knn_scaler_mean": scaler.mean_.tolist(),
            "knn_scaler_scale": scaler.scale_.tolist(),
            "knn_acc": knn_acc,
            "cnn_acc": cnn_acc,
        },
        checkpoint_path,
    )

    summary_png = assets_dir / "result_summary.png"
    _render_summary_png(
        x_test=x_test,
        y_test=y_test,
        knn_preds=knn_preds,
        cnn_preds=cnn_preds,
        knn_acc=knn_acc,
        cnn_acc=cnn_acc,
        knn_f1=knn_f1,
        cnn_f1=cnn_f1,
        knn_cm=knn_cm,
        cnn_cm=cnn_cm,
        loss_curve=loss_curve,
        out_path=summary_png,
    )

    demo_gif = assets_dir / "demo.gif"
    _render_demo_gif(
        model=model,
        scaler=scaler,
        knn=knn,
        x_test=x_test,
        y_test=y_test,
        cnn_probs=cnn_probs,
        knn_preds=knn_preds,
        out_gif=demo_gif,
    )

    return ExperimentResults(
        knn_acc=knn_acc,
        knn_f1=knn_f1,
        knn_cm=knn_cm,
        cnn_acc=cnn_acc,
        cnn_f1=cnn_f1,
        cnn_cm=cnn_cm,
        acc_delta_pct=acc_delta_pct,
        pretext_acc=pretext_acc,
        frozen_params=frozen_params,
        trainable_head_params=trainable_head_params,
        checkpoint_path=checkpoint_path,
        summary_png=summary_png,
        demo_gif=demo_gif,
        sample_paths=sample_paths,
    )


def predict_single_leaf(
    rgb_img: np.ndarray,
    checkpoint_path: Path,
) -> Tuple[str, Dict[str, float], str, np.ndarray]:
    """Load saved TransferLeafDiseaseCNN weights and diagnose a single RGB leaf photo."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    backbone = BotanicalConvBackbone()
    model = TransferLeafDiseaseCNN(backbone=backbone, num_classes=len(DISEASE_CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    inp = _images_to_tensor(rgb_img[None, ...], target_size=64)
    with torch.no_grad():
        probs = torch.softmax(model(inp)[0], dim=0).numpy()

    top_idx = int(probs.argmax())
    pred_name = DISEASE_CLASSES[top_idx]
    prob_dict = {cls: float(probs[i]) for i, cls in enumerate(DISEASE_CLASSES)}
    overlay = compute_spatial_activation_overlay(model, rgb_img)
    return pred_name, prob_dict, AGRONOMY_ADVICE[pred_name], overlay
