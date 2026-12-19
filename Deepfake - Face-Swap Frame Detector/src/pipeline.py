"""Dual-Branch Spatial + High-Frequency SRM Residual CNN, Video Majority Voting & Grad-CAM / Occlusion Saliency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from .utils import ROI_SIZE, VideoClipSample


class ForensicFaceCNN(nn.Module):
    """Combines RGB illumination cues + high-pass Laplacian forensic residual cues with Grad-CAM hookable conv3."""

    def __init__(self) -> None:
        super().__init__()
        # Fixed high-pass SRM residual filter bank prepended cleanly as 3 extra channels -> 6-channel input
        hp_k = torch.tensor(
            [[[-1.0, 2.0, -1.0], [2.0, -4.0, 2.0], [-1.0, 2.0, -1.0]]], dtype=torch.float32
        ) / 4.0
        self.register_buffer("srm_weight", hp_k.unsqueeze(0).repeat(3, 1, 1, 1))

        self.block1 = nn.Sequential(
            nn.Conv2d(6, 20, 3, padding=1),
            nn.BatchNorm2d(20),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(20, 36, 3, padding=1),
            nn.BatchNorm2d(36),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(36, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),  # 16x16 spatial map for high-resolution Grad-CAM!
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(48, 2),
        )

    def extract_forensic_input(self, x: torch.Tensor) -> torch.Tensor:
        hp = nn.functional.conv2d(x, self.srm_weight, padding=1, groups=3) * 4.0
        return torch.cat([x, hp], dim=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.extract_forensic_input(x)
        return self.conv3(self.block2(self.block1(z)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def train_forensic_cnn(
    x_tr: np.ndarray, y_tr: np.ndarray, epochs: int = 16, batch_size: int = 32, seed: int = 42
) -> ForensicFaceCNN:
    torch.manual_seed(seed)
    model = ForensicFaceCNN()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), batch_size):
            idx = perm[s : s + batch_size]
            loss = crit(model(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    return model


def compute_gradcam_and_occlusion(model: ForensicFaceCNN, crop_chw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 64x64 Grad-CAM heatmap AND Week-12 Sliding Occlusion Sensitivity map for class 1 (Fake)."""
    model.eval()
    x = torch.from_numpy(crop_chw[None]).requires_grad_(True)

    # 1. Exact Grad-CAM on 16x16 `conv3` activation map
    fmap = model.forward_features(x)
    fmap.retain_grad()
    logits = model.head(fmap)
    score_fake = logits[0, 1]
    model.zero_grad()
    score_fake.backward()

    grads = fmap.grad[0]            # (48, 16, 16)
    acts = fmap.detach()[0]         # (48, 16, 16)
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=0)).numpy()
    cam = cv2.resize(cam, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_CUBIC)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)

    # 2. Week-12 Sliding Patch Occlusion Sensitivity (12x12 gray patch, stride 4)
    with torch.no_grad():
        base_prob = float(torch.softmax(model(torch.from_numpy(crop_chw[None])), dim=1)[0, 1])

    patch_sz, stride = 12, 4
    occ_batches = []
    coords = []
    mean_val = float(crop_chw.mean())
    for y0 in range(0, ROI_SIZE - patch_sz + 1, stride):
        for x0 in range(0, ROI_SIZE - patch_sz + 1, stride):
            pert = crop_chw.copy()
            pert[:, y0 : y0 + patch_sz, x0 : x0 + patch_sz] = mean_val
            occ_batches.append(pert)
            coords.append((x0, y0))

    with torch.no_grad():
        occ_probs = torch.softmax(model(torch.from_numpy(np.stack(occ_batches))), dim=1)[:, 1].numpy()

    occ_map = np.zeros((ROI_SIZE, ROI_SIZE), dtype=np.float32)
    counts = np.zeros((ROI_SIZE, ROI_SIZE), dtype=np.float32)
    for (x0, y0), p in zip(coords, occ_probs):
        drop = max(0.0, base_prob - float(p))
        occ_map[y0 : y0 + patch_sz, x0 : x0 + patch_sz] += drop
        counts[y0 : y0 + patch_sz, x0 : x0 + patch_sz] += 1.0
    occ_map /= np.maximum(counts, 1.0)
    occ_map = (occ_map - occ_map.min()) / (occ_map.max() - occ_map.min() + 1e-6)
    return cam, occ_map


@dataclass
class DeepfakeEvalSummary:
    frame_acc_pct: float
    frame_auc: float
    video_majority_acc_pct: float
    clip_probs: List[float]


def evaluate_video_clips(model: ForensicFaceCNN, clips: List[VideoClipSample]) -> DeepfakeEvalSummary:
    model.eval()
    all_frame_probs, all_frame_gt = [], []
    vid_correct = 0
    clip_mean_probs: List[float] = []

    with torch.no_grad():
        for clip in clips:
            probs = torch.softmax(model(torch.from_numpy(clip.crops_chw)), dim=1)[:, 1].numpy()
            all_frame_probs.extend(probs.tolist())
            all_frame_gt.extend([clip.is_fake] * len(probs))

            # Frame-level binary votes -> Video-level Majority Vote!
            frame_votes = (probs >= 0.5).astype(int)
            maj_vote = 1 if frame_votes.sum() > (len(frame_votes) / 2.0) else 0
            if maj_vote == clip.is_fake:
                vid_correct += 1
            clip_mean_probs.append(float(probs.mean()))

    fp_arr = np.array(all_frame_probs)
    fg_arr = np.array(all_frame_gt)
    f_acc = 100.0 * float(((fp_arr >= 0.5).astype(int) == fg_arr).mean())
    f_auc = float(roc_auc_score(fg_arr, fp_arr))
    v_acc = 100.0 * vid_correct / len(clips)
    return DeepfakeEvalSummary(f_acc, f_auc, v_acc, clip_mean_probs)
