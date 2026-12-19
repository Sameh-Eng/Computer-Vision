"""Core Multi-Exposure HDR Fusion, De-Ghosting, and Tone-Mapping Pipeline."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from .utils import linear_to_srgb, srgb_to_linear


def compute_hat_weights(images_bgr: List[np.ndarray]) -> np.ndarray:
    """Compute Debevec-Malik hat weights w(Z) with extreme-bracket boundary support.

    Returns array of shape (N, H, W, 3) in float32.
    """
    n_frames = len(images_bgr)
    weights = []
    for idx, img in enumerate(images_bgr):
        z = img.astype(np.float32) / 255.0
        # Classic tent / hat weight peaking at mid-exposure z = 0.5
        w = np.maximum(0.0, 1.0 - 2.0 * np.abs(z - 0.5))

        # Suppress heavily clipped/crushed values in interior brackets
        if idx > 0:
            w = np.where(z > 0.965, 0.0, w)
        if idx < n_frames - 1:
            w = np.where(z < 0.03, 0.0, w)

        # Boundary preservation: shortest exposure resolves blazing highlights (z -> 1),
        # longest exposure resolves deep temple shadows (z -> 0).
        if idx == 0:
            w = np.where(z > 0.5, np.maximum(w, 0.90), w)
        elif idx == n_frames - 1:
            w = np.where(z < 0.5, np.maximum(w, 0.90), w)

        weights.append(w.astype(np.float32))
    return np.stack(weights, axis=0)


def merge_irradiance(
    linear_stack: np.ndarray,
    weights: np.ndarray,
    shutter_times: np.ndarray,
) -> np.ndarray:
    """Merge linearized exposures into a high-dynamic-range irradiance map.

    E = sum_k(w_k * Z_k / dt_k) / sum_k(w_k)
    """
    dt = shutter_times.reshape((-1, 1, 1, 1)).astype(np.float32)
    per_frame_rad = linear_stack / np.maximum(dt, 1e-8)

    w_sum = np.sum(weights, axis=0)
    weighted_rad = np.sum(weights * per_frame_rad, axis=0)

    # Fallback if every frame had zero weight at any pixel
    fallback = per_frame_rad[len(shutter_times) // 2]
    hdr = np.where(w_sum > 1e-5, weighted_rad / np.maximum(w_sum, 1e-5), fallback)
    return np.maximum(hdr, 1e-5).astype(np.float32)


def detect_and_suppress_ghosts(
    images_bgr: List[np.ndarray],
    linear_stack: np.ndarray,
    base_weights: np.ndarray,
    shutter_times: np.ndarray,
    ref_idx: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect moving objects relative to the 0 EV reference exposure and zero off-ref weights.

    Returns:
        deghost_weights: (N, H, W, 3) updated exposure weights
        ghost_union_mask: (H, W) float32 [0, 1] spatial map of detected motion ghosts
        log_variance_map: (H, W) float32 cross-exposure log2-radiance variance map
    """
    n_frames, h, w, _ = linear_stack.shape
    dt = shutter_times.reshape((-1, 1, 1, 1)).astype(np.float32)
    per_frame_rad = linear_stack / np.maximum(dt, 1e-8)

    z_stack = np.stack([img.astype(np.float32) / 255.0 for img in images_bgr], axis=0)
    z_gray = np.mean(z_stack, axis=-1)  # (N, H, W)
    rad_lum = (
        0.114 * per_frame_rad[..., 0]
        + 0.587 * per_frame_rad[..., 1]
        + 0.299 * per_frame_rad[..., 2]
    )  # (N, H, W)

    # Cross-exposure weighted log2-radiance variance relative to median radiance
    log_rad = np.log2(np.maximum(rad_lum, 1e-4))
    valid_obs = (z_gray > 0.035) & (z_gray < 0.965)
    # Include shortest exposure bright pixels and longest exposure dark pixels
    valid_obs[0] |= z_gray[0] >= 0.965
    valid_obs[-1] |= z_gray[-1] <= 0.035

    valid_count = np.maximum(np.sum(valid_obs, axis=0), 1)
    masked_log = np.where(valid_obs, log_rad, np.nan)
    with np.errstate(all="ignore"):
        med_log = np.nanmedian(masked_log, axis=0)
        med_log = np.nan_to_num(med_log, nan=0.0)
        sq_diff = np.where(valid_obs, (log_rad - med_log[None, ...]) ** 2, 0.0)
    log_variance_map = (np.sum(sq_diff, axis=0) / valid_count).astype(np.float32)

    z_ref = z_gray[ref_idx]
    rad_ref = rad_lum[ref_idx]
    log_ref = np.log2(np.maximum(rad_ref, 1e-4))

    ref_well_exposed = (z_ref > 0.06) & (z_ref < 0.955)
    ref_saturated = z_ref >= 0.955

    deghost_weights = base_weights.copy()
    ghost_accum = np.zeros((h, w), dtype=np.float32)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    for k in range(n_frames):
        if k == ref_idx:
            continue

        zk = z_gray[k]
        rad_k = rad_lum[k]
        log_k = np.log2(np.maximum(rad_k, 1e-4))

        # Case A: Reference (0 EV) is unsaturated & above noise floor.
        # Flag frame k if frame k is unsaturated/above-floor AND deviates > 0.72 stops,
        # OR if frame k saturated despite reference predicting it should NOT saturate,
        # OR if frame k crushed black despite reference predicting plenty of light.
        predicted_zk_lin = linear_stack[ref_idx].mean(axis=-1) * (shutter_times[k] / shutter_times[ref_idx])
        inconsistent_mid = (
            ref_well_exposed
            & (zk > 0.025)
            & (zk < 0.965)
            & (np.abs(log_k - log_ref) > 0.70)
        )
        unexpected_sat = ref_well_exposed & (zk >= 0.965) & (predicted_zk_lin < 0.65)
        unexpected_dark = ref_well_exposed & (zk <= 0.03) & (predicted_zk_lin > 0.04)

        # Case B: Reference (0 EV) is saturated (bright sky >= rad_ref_lower_bound),
        # yet shorter exposure k reports a dark foreground object (e.g. swaying palm frond).
        inconsistent_sky = ref_saturated & (zk < 0.92) & (rad_k < 0.55 * rad_ref)

        raw_ghost_k = (
            inconsistent_mid | unexpected_sat | unexpected_dark | inconsistent_sky
        ).astype(np.uint8) * 255

        # Morphological cleanup + soft feathering to avoid halo seams
        cleaned = cv2.morphologyEx(raw_ghost_k, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close)
        cleaned = cv2.dilate(cleaned, kernel_dilate, iterations=1)
        soft_mask = cv2.GaussianBlur(cleaned.astype(np.float32) / 255.0, (9, 9), 2.2)
        soft_mask = np.clip(soft_mask, 0.0, 1.0)

        ghost_accum = np.maximum(ghost_accum, soft_mask)
        deghost_weights[k] *= (1.0 - soft_mask)[..., None]

    # Ensure reference frame (or clean short-exposure sky fallback where ref is saturated) has positive weight
    ref_boost = (ghost_accum > 0.15) & (~ref_saturated)
    deghost_weights[ref_idx] = np.where(
        ref_boost[..., None],
        np.maximum(deghost_weights[ref_idx], 0.85),
        deghost_weights[ref_idx],
    )

    # If all shorter exposures were suppressed at a saturated-ref pixel, fall back to max-radiance short frame
    total_w = np.sum(deghost_weights, axis=0)
    starved = np.mean(total_w, axis=-1) < 1e-3
    if np.any(starved):
        # Pick index 1 (-1 EV) or index 0 (-2 EV) with higher radiance (unoccluded sky)
        pick_0 = rad_lum[0] >= rad_lum[1]
        deghost_weights[0] = np.where((starved & pick_0)[..., None], 1.0, deghost_weights[0])
        deghost_weights[1] = np.where((starved & (~pick_0))[..., None], 1.0, deghost_weights[1])

    return deghost_weights, ghost_accum, log_variance_map


def tonemap_reinhard_with_detail(radiance_bgr: np.ndarray) -> np.ndarray:
    """Apply OpenCV Reinhard tone-mapping plus bilateral log-luminance local detail boost."""
    rad_f32 = np.maximum(radiance_bgr.astype(np.float32), 1e-5)
    # Scale radiance to balanced key value before cv2.createTonemapReinhard
    log_mean = float(np.exp(np.mean(np.log(rad_f32 + 1e-5))))
    rad_scaled = (rad_f32 / max(log_mean, 1e-4)) * 0.22

    reinhard = cv2.createTonemapReinhard(
        gamma=2.15,
        intensity=-0.15,
        light_adapt=0.88,
        color_adapt=0.15,
    )
    ldr = reinhard.process(rad_scaled)
    ldr = np.nan_to_num(ldr, nan=0.0, posinf=1.0, neginf=0.0)
    ldr = np.clip(ldr, 0.0, 1.0)

    # Bilateral local detail enhancement on luminance channel
    lum = 0.114 * ldr[..., 0] + 0.587 * ldr[..., 1] + 0.299 * ldr[..., 2]
    log_lum = np.log10(np.maximum(lum, 1e-4)).astype(np.float32)
    base_log = cv2.bilateralFilter(log_lum, d=9, sigmaColor=0.22, sigmaSpace=15.0)
    detail_log = log_lum - base_log

    boosted_lum = np.power(10.0, base_log + 1.65 * detail_log)
    ratio = boosted_lum / np.maximum(lum, 1e-4)
    out = np.clip(ldr * ratio[..., None], 0.0, 1.0)

    # Gentle percentile stretch to utilize full 8-bit dynamic display range without clipping
    p_low, p_high = np.percentile(out, [0.4, 99.7])
    out = np.clip((out - p_low) / max(p_high - p_low, 1e-4), 0.0, 1.0)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def run_mertens_fusion(
    deghost_radiance_bgr: np.ndarray,
    shutter_times: np.ndarray,
) -> np.ndarray:
    """Synthesize aligned bracket from de-ghosted radiance and fuse via Mertens Exposure Fusion."""
    virtual_bracket: List[np.ndarray] = []
    for dt in shutter_times:
        srgb = linear_to_srgb(np.clip(deghost_radiance_bgr * float(dt), 0.0, 1.0))
        virtual_bracket.append(np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8))

    mertens = cv2.createMergeMertens(
        contrast_weight=1.0,
        saturation_weight=1.0,
        exposure_weight=1.0,
    )
    fused = mertens.process(virtual_bracket)
    fused = np.nan_to_num(fused, nan=0.0, posinf=1.0, neginf=0.0)
    p_low, p_high = np.percentile(fused, [0.5, 99.6])
    fused = np.clip((fused - p_low) / max(p_high - p_low, 1e-4), 0.0, 1.0)
    return np.clip(np.round(fused * 255.0), 0, 255).astype(np.uint8)


def compute_entropy_bits(img_bgr: np.ndarray) -> float:
    """Compute 8-bit Shannon luminance entropy in bits."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    probs = hist / max(float(hist.sum()), 1.0)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def compute_clipping_percentages(img_bgr: np.ndarray) -> Tuple[float, float, float]:
    """Return (shadow_clip_pct, highlight_clip_pct, total_clip_pct) using [8, 247] thresholds."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    n_px = float(gray.size)
    shadow_pct = 100.0 * float(np.sum(gray <= 8)) / n_px
    highlight_pct = 100.0 * float(np.sum(gray >= 247)) / n_px
    return shadow_pct, highlight_pct, shadow_pct + highlight_pct


def run_hdr_pipeline(dataset: Dict[str, object]) -> Dict[str, object]:
    """Execute full HDR linearization, merging, de-ghosting, tone-mapping, and metric evaluation."""
    images_bgr: List[np.ndarray] = dataset["images_bgr"]  # type: ignore[assignment]
    shutter_times: np.ndarray = dataset["shutter_times"]  # type: ignore[assignment]
    gt_radiance_bgr: np.ndarray = dataset["gt_radiance_bgr"]  # type: ignore[assignment]
    motion_union_mask: np.ndarray = dataset["motion_union_mask"]  # type: ignore[assignment]

    # 1. Invert sRGB camera response curve
    linear_stack = np.stack([srgb_to_linear(img) for img in images_bgr], axis=0)

    # 2. Hat-function exposure weights
    hat_weights = compute_hat_weights(images_bgr)

    # 3. Naive (ghosted) HDR radiance merge
    hdr_ghosted = merge_irradiance(linear_stack, hat_weights, shutter_times)

    # 4. Stretch Goal: Motion ghost detection & weight suppression relative to 0 EV
    deghost_weights, ghost_mask, log_var_map = detect_and_suppress_ghosts(
        images_bgr=images_bgr,
        linear_stack=linear_stack,
        base_weights=hat_weights,
        shutter_times=shutter_times,
        ref_idx=2,
    )
    hdr_deghosted = merge_irradiance(linear_stack, deghost_weights, shutter_times)

    # 5. Tone-mapping (Reinhard + local bilateral detail) & Mertens Exposure Fusion
    ldr_ghosted = tonemap_reinhard_with_detail(hdr_ghosted)
    ldr_deghosted = tonemap_reinhard_with_detail(hdr_deghosted)
    ldr_gt_ref = tonemap_reinhard_with_detail(gt_radiance_bgr)
    ldr_mertens = run_mertens_fusion(hdr_deghosted, shutter_times)

    # 6. Quantitative Metrics
    ref_0ev = images_bgr[2]
    entropy_0ev = compute_entropy_bits(ref_0ev)
    entropy_hdr = compute_entropy_bits(ldr_deghosted)
    entropy_mertens = compute_entropy_bits(ldr_mertens)

    shd_0ev, hlt_0ev, tot_clip_0ev = compute_clipping_percentages(ref_0ev)
    shd_hdr, hlt_hdr, tot_clip_hdr = compute_clipping_percentages(ldr_deghosted)

    # Ghost artifact RMSE inside the motion-swept region (8-bit RGB scale [0..255])
    roi = motion_union_mask > 0
    diff_ghosted = ldr_ghosted.astype(np.float32) - ldr_gt_ref.astype(np.float32)
    diff_deghosted = ldr_deghosted.astype(np.float32) - ldr_gt_ref.astype(np.float32)

    rmse_ghosted_roi = float(np.sqrt(np.mean(diff_ghosted[roi] ** 2)))
    rmse_deghosted_roi = float(np.sqrt(np.mean(diff_deghosted[roi] ** 2)))
    rmse_reduction_pct = 100.0 * (1.0 - rmse_deghosted_roi / max(rmse_ghosted_roi, 1e-5))

    recovered_dr = float(np.percentile(hdr_deghosted, 99.95) / max(np.percentile(hdr_deghosted, 0.05), 1e-5))
    recovered_stops = float(np.log2(max(recovered_dr, 1.0)))

    metrics = {
        "scene_dynamic_range_ratio": float(dataset["scene_dynamic_range"]),
        "recovered_dynamic_range_ratio": recovered_dr,
        "recovered_stops": recovered_stops,
        "entropy_0ev_bits": entropy_0ev,
        "entropy_hdr_bits": entropy_hdr,
        "entropy_mertens_bits": entropy_mertens,
        "shadow_clip_0ev_pct": shd_0ev,
        "highlight_clip_0ev_pct": hlt_0ev,
        "total_clip_0ev_pct": tot_clip_0ev,
        "shadow_clip_hdr_pct": shd_hdr,
        "highlight_clip_hdr_pct": hlt_hdr,
        "total_clip_hdr_pct": tot_clip_hdr,
        "ghost_rmse_before": rmse_ghosted_roi,
        "ghost_rmse_after": rmse_deghosted_roi,
        "ghost_rmse_reduction_pct": rmse_reduction_pct,
    }

    return {
        "linear_stack": linear_stack,
        "hat_weights": hat_weights,
        "deghost_weights": deghost_weights,
        "hdr_ghosted": hdr_ghosted,
        "hdr_deghosted": hdr_deghosted,
        "ghost_mask": ghost_mask,
        "log_var_map": log_var_map,
        "ldr_ghosted": ldr_ghosted,
        "ldr_deghosted": ldr_deghosted,
        "ldr_mertens": ldr_mertens,
        "ldr_gt_ref": ldr_gt_ref,
        "metrics": metrics,
    }
