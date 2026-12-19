"""Classical edge/texture crowd density proxy vs. PyTorch Dilated CSRNet-lite 2D density regressor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

from .utils import (
    DENS_H,
    DENS_W,
    SCENE_H,
    SCENE_W,
    SURGE_DNDT_THRESH,
    SURVEILLANCE_FPS,
    THRESH_CAUTION,
    THRESH_OVERCROWDED,
)


class ClassicalEdgeTextureProxy:
    """Classical baseline: grid Canny edge density + Sobel gradient energy + Laplacian texture -> Ridge count."""

    def __init__(self) -> None:
        self.reg = Ridge(alpha=1.0)

    @staticmethod
    def extract_features(bgr_frames: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray]]:
        feats = []
        spatial_maps = []
        for img in bgr_frames:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges = (cv2.Canny(gray, 55, 145) > 0).astype(np.float32)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(gx * gx + gy * gy) / 255.0
            lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)) / 255.0

            # 4x4 spatial grid pooling + global statistics
            grid_e = cv2.resize(edges, (4, 4), interpolation=cv2.INTER_AREA).ravel()
            grid_m = cv2.resize(mag, (4, 4), interpolation=cv2.INTER_AREA).ravel()
            f_vec = np.concatenate([grid_e, grid_m, [edges.mean(), mag.mean(), lap.mean()]])
            feats.append(f_vec)

            coarse_map = cv2.resize(0.6 * edges + 0.4 * mag, (DENS_W, DENS_H), interpolation=cv2.INTER_AREA)
            spatial_maps.append(coarse_map)
        return np.stack(feats), spatial_maps

    def fit(self, train_bgr: List[np.ndarray], train_counts: np.ndarray) -> None:
        x_feat, _ = self.extract_features(train_bgr)
        self.reg.fit(x_feat, train_counts)

    def predict(self, bgr_frames: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray]]:
        x_feat, coarse_maps = self.extract_features(bgr_frames)
        counts = np.clip(self.reg.predict(x_feat), 0.0, None)
        norm_maps = []
        for c, m in zip(counts, coarse_maps):
            s = float(m.sum())
            norm_maps.append(m * (float(c) / s) if s > 1e-6 else np.zeros_like(m))
        return counts, norm_maps


class DilatedCSRNetLite(nn.Module):
    """Lightweight CSRNet-inspired front-end + dilated conv back-end mapping (3, 112, 160) -> (1, 56, 80).

    Outputs scaled density (x100 per pixel) with ReLU activation so zero-crowd background pixels stay exact 0.
    """

    DENSITY_SCALE = 100.0

    def __init__(self) -> None:
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112x160 -> 56x80
            nn.Conv2d(16, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.dilated_backend = nn.Sequential(
            nn.Conv2d(24, 24, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 16, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        # Initialize output bias slightly positive so ReLU doesn't start dead
        nn.init.constant_(self.dilated_backend[-2].bias, 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dilated_backend(self.frontend(x))


def train_density_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 24,
    batch_size: int = 24,
    lr: float = 4e-3,
    seed: int = 42,
) -> Tuple[DilatedCSRNetLite, List[float]]:
    """Train DilatedCSRNetLite on scaled density maps (x100) with spatial MSE + count L1 loss."""
    torch.manual_seed(seed)
    model = DilatedCSRNetLite()
    scale = DilatedCSRNetLite.DENSITY_SCALE
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    x_t = torch.from_numpy(x_train)
    y_t = torch.from_numpy(y_train * scale)
    n = len(x_t)
    history: List[float] = []

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = x_t[idx], y_t[idx]
            pred_scaled = model(xb)

            spatial_loss = nn.functional.mse_loss(pred_scaled, yb)
            pred_cnt = pred_scaled.sum(dim=(1, 2, 3)) / scale
            true_cnt = yb.sum(dim=(1, 2, 3)) / scale
            count_loss = nn.functional.smooth_l1_loss(pred_cnt, true_cnt) * 0.08
            loss = spatial_loss + count_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item()) * len(idx)
        scheduler.step()
        history.append(ep_loss / n)

    model.eval()
    return model, history


def predict_density_cnn(model: DilatedCSRNetLite, x_net: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return predicted headcounts (N,) and unscaled 2D density maps (N, DENS_H, DENS_W)."""
    model.eval()
    with torch.no_grad():
        preds = (model(torch.from_numpy(x_net)).squeeze(1) / DilatedCSRNetLite.DENSITY_SCALE).numpy()
    counts = preds.sum(axis=(1, 2))
    return counts, preds


@dataclass
class SurgeMonitorResult:
    times_sec: np.ndarray
    gt_counts: np.ndarray
    cnn_counts: np.ndarray
    classical_counts: np.ndarray
    rate_dndt: np.ndarray
    states: List[str]
    surge_flags: List[bool]
    first_surge_frame: int | None
    first_overcrowded_frame: int | None
    lead_time_sec: float


def analyze_surge_sequence(
    gt_counts: List[int],
    cnn_counts: np.ndarray,
    classical_counts: np.ndarray,
) -> SurgeMonitorResult:
    """Compute smoothed dN/dt crowd inflow rate and early-warning surge lead time."""
    n = len(gt_counts)
    dt = 1.0 / SURVEILLANCE_FPS
    times = np.arange(n, dtype=np.float32) * dt

    # 3-frame causal moving average on CNN count before differentiating
    smooth_cnt = np.copy(cnn_counts)
    for t in range(1, n):
        w0 = max(0, t - 2)
        smooth_cnt[t] = float(np.mean(cnn_counts[w0 : t + 1]))

    rate_dndt = np.zeros(n, dtype=np.float32)
    for t in range(1, n):
        step_back = min(t, 2)
        rate_dndt[t] = (smooth_cnt[t] - smooth_cnt[t - step_back]) / (step_back * dt)

    states: List[str] = []
    surge_flags: List[bool] = []
    first_surge: int | None = None
    first_over: int | None = None

    for t in range(n):
        c = float(cnn_counts[t])
        if c >= THRESH_OVERCROWDED:
            state = "OVERCROWDED"
            if first_over is None:
                first_over = t
        elif c >= THRESH_CAUTION:
            state = "CAUTION"
        else:
            state = "SAFE"
        states.append(state)

        is_surging = bool(rate_dndt[t] >= SURGE_DNDT_THRESH and state != "OVERCROWDED")
        surge_flags.append(is_surging)
        if is_surging and first_surge is None:
            first_surge = t

    lead_sec = 0.0
    if first_surge is not None and first_over is not None and first_over > first_surge:
        lead_sec = float((first_over - first_surge) * dt)

    return SurgeMonitorResult(
        times_sec=times,
        gt_counts=np.array(gt_counts, dtype=np.float32),
        cnn_counts=cnn_counts,
        classical_counts=classical_counts,
        rate_dndt=rate_dndt,
        states=states,
        surge_flags=surge_flags,
        first_surge_frame=first_surge,
        first_overcrowded_frame=first_over,
        lead_time_sec=lead_sec,
    )


def render_annotated_hud_frame(
    frame_bgr: np.ndarray,
    dmap: np.ndarray,
    frame_idx: int,
    gt_cnt: int,
    pred_cnt: float,
    dndt: float,
    state: str,
    is_surging: bool,
) -> np.ndarray:
    """Render side-by-side raw camera feed + Jet density heatmap overlay with safety & surge HUD."""
    up_dmap = cv2.resize(dmap, (SCENE_W, SCENE_H), interpolation=cv2.INTER_CUBIC)
    norm_d = np.clip(up_dmap / 0.11, 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((norm_d * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    blended = cv2.addWeighted(frame_bgr, 0.45, heat_bgr, 0.55, 0)

    banner_h = 46
    panel_w = SCENE_W * 2 + 12
    canvas = np.full((SCENE_H + banner_h + 10, panel_w, 3), (24, 27, 34), dtype=np.uint8)
    canvas[banner_h : banner_h + SCENE_H, 4 : 4 + SCENE_W] = frame_bgr
    canvas[banner_h : banner_h + SCENE_H, SCENE_W + 8 : SCENE_W * 2 + 8] = blended

    state_colors: Dict[str, Tuple[int, int, int]] = {
        "SAFE": (72, 196, 92),
        "CAUTION": (40, 195, 245),
        "OVERCROWDED": (55, 62, 235),
    }
    scol = state_colors.get(state, (200, 200, 200))

    cv2.putText(
        canvas,
        f"t={frame_idx / SURVEILLANCE_FPS:4.1f}s | GT: {gt_cnt:3d} | CNN: {pred_cnt:5.1f} | dN/dt: {dndt:+5.1f}/s",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (238, 242, 246),
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(canvas, (10, 25), (145, 42), scol, -1)
    cv2.putText(canvas, f"STATUS: {state}", (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (15, 18, 22), 1, cv2.LINE_AA)

    if is_surging:
        cv2.rectangle(canvas, (154, 25), (376, 42), (35, 128, 255), -1)
        cv2.putText(
            canvas,
            "EARLY SURGE ALERT (dN/dt HIGH)",
            (160, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        "Elevated Plaza Feed",
        (12, banner_h + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Elevated Plaza Feed",
        (12, banner_h + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (250, 250, 250),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "CSRNet-Lite Density Heatmap",
        (SCENE_W + 16, banner_h + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (250, 250, 250),
        1,
        cv2.LINE_AA,
    )
    return canvas
