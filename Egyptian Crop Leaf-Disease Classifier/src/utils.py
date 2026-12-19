"""Utilities for leaf image synthesis, classical HSV + GLCM feature extraction, and visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


DISEASE_CLASSES = [
    "Healthy",
    "Early Blight",
    "Late Blight",
    "Yellow Leaf Curl",
    "Bacterial Spot",
]

AGRONOMY_ADVICE = {
    "Healthy": "No pathogen detected. Maintain drip irrigation schedule and routine canopy scouting.",
    "Early Blight": "Alternaria target-ring lesions detected. Prune lower infected leaves and apply copper/mancozeb fungicide.",
    "Late Blight": "Water-soaked Phytophthora blight detected. Isolate affected rows immediately and avoid overhead irrigation.",
    "Yellow Leaf Curl": "TYLCV chlorosis & margin curl detected. Control whitefly (Bemisia tabaci) vectors and remove severely stunted plants.",
    "Bacterial Spot": "Xanthomonas necrotic specks detected. Apply fixed-copper bactericide and avoid working in wet foliage.",
}


def _make_soil_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Create realistic Nile-delta soil/sand field background with uneven illumination."""
    base_rgb = np.array(
        [
            rng.uniform(118, 168),
            rng.uniform(102, 146),
            rng.uniform(82, 122),
        ],
        dtype=np.float32,
    )
    bg = np.ones((h, w, 3), dtype=np.float32) * base_rgb
    grain = rng.normal(0.0, rng.uniform(10.0, 20.0), size=(h, w, 1)).astype(np.float32)
    coarse = rng.normal(0.0, 18.0, size=(h // 4, w // 4, 3)).astype(np.float32)
    coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    bg = bg + grain + coarse
    return np.clip(bg, 15, 245)


def _leaf_mask_and_veins(
    h: int,
    w: int,
    rng: np.random.Generator,
    curl_factor: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a rotated crop leaf mask, distance-to-margin map, and venation map."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w * 0.5 + rng.uniform(-0.07, 0.07) * w
    cy = h * 0.5 + rng.uniform(-0.07, 0.07) * h
    angle = rng.uniform(-np.pi, np.pi)

    dx = xx - cx
    dy = yy - cy
    u = dx * np.cos(angle) + dy * np.sin(angle)
    v = -dx * np.sin(angle) + dy * np.cos(angle)

    length = w * rng.uniform(0.34, 0.42)
    width = h * rng.uniform(0.21, 0.27) * (1.0 - 0.25 * curl_factor)

    # Tapered botanical ovate leaf profile + slight serration + curl distortion
    u_norm = u / (length + 1e-6)
    v_warp = v + curl_factor * 5.5 * np.sin(u_norm * 3.2)
    taper = np.clip(1.0 - 0.30 * u_norm, 0.35, 1.35)
    serration = 1.0 + 0.035 * np.sin(14.0 * np.arctan2(v_warp, u + 1e-5))
    ellipse_r = np.sqrt((u_norm) ** 2 + (v_warp / (width * taper + 1e-6)) ** 2)

    mask = (ellipse_r <= serration).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (3, 3), 0.7)
    binary_mask = (mask > 0.45).astype(np.uint8)

    dist = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
    max_dist = float(dist.max()) + 1e-6
    dist_norm = dist / max_dist

    # Midrib + branching lateral veins
    midrib = np.exp(-((v_warp) ** 2) / (2.0 * (1.25) ** 2)) * (np.abs(u_norm) < 0.94)
    lateral_phase = np.abs(((u_norm * 5.5) - np.abs(v_warp) / (width * 0.65 + 1e-5)) % 1.0 - 0.5)
    laterals = np.exp(-((lateral_phase) ** 2) / (2.0 * (0.065) ** 2)) * (dist_norm > 0.08)
    veins = np.clip(midrib * 0.9 + laterals * 0.48, 0.0, 1.0) * binary_mask
    return binary_mask.astype(np.float32), dist_norm, veins


def synthesize_leaf_image(
    class_idx: int,
    rng: np.random.Generator,
    size: int = 96,
) -> np.ndarray:
    """Synthesize a realistic RGB crop leaf field image for one of the 5 disease classes."""
    h = w = size
    curl = rng.uniform(0.65, 1.0) if class_idx == 3 else rng.uniform(0.0, 0.12)
    bg = _make_soil_background(h, w, rng)
    mask, dist_norm, veins = _leaf_mask_and_veins(h, w, rng, curl_factor=curl)

    # Healthy chlorophyll base (RGB) with natural cultivar variation
    green_base = np.array(
        [
            rng.uniform(48, 86),
            rng.uniform(122, 165),
            rng.uniform(40, 72),
        ],
        dtype=np.float32,
    )
    leaf = np.ones((h, w, 3), dtype=np.float32) * green_base
    micro_tex = rng.normal(0.0, 5.5, size=(h, w, 3)).astype(np.float32)
    leaf += micro_tex

    # Veins are slightly lighter yellow-green on healthy leaves
    vein_tint = np.array([28.0, 34.0, 14.0], dtype=np.float32)
    leaf += veins[..., None] * vein_tint

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    leaf_coords = np.argwhere(mask > 0.5)

    if len(leaf_coords) > 20:
        if class_idx == 0:
            # Healthy: subtle specular dew/sun sheen + natural minor color variation
            cx_s, cy_s = leaf_coords[rng.integers(0, len(leaf_coords))]
            sheen = np.exp(-((xx - cy_s) ** 2 + (yy - cx_s) ** 2) / (2.0 * (size * 0.16) ** 2))
            leaf += sheen[..., None] * np.array([16.0, 20.0, 14.0], dtype=np.float32)
            # Occasional harmless dust fleck so simple pixel-min thresholds don't cheat
            if rng.random() < 0.65:
                fy, fx = leaf_coords[rng.integers(0, len(leaf_coords))]
                fleck = np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2.0 * 1.8**2))
                leaf = leaf * (1.0 - 0.35 * fleck[..., None]) + fleck[..., None] * np.array([125, 132, 92], dtype=np.float32)

        elif class_idx == 1:
            # Early Blight: 3-6 medium concentric "target-ring" brown lesions with chlorotic halo
            n_lesions = int(rng.integers(3, 7))
            for _ in range(n_lesions):
                ly, lx = leaf_coords[rng.integers(0, len(leaf_coords))]
                r_lesion = rng.uniform(size * 0.065, size * 0.115)
                r_map = np.sqrt((xx - lx) ** 2 + (yy - ly) ** 2)

                halo = np.clip(1.0 - r_map / (r_lesion * 1.55), 0.0, 1.0) ** 1.4
                core = (r_map <= r_lesion).astype(np.float32)
                core = cv2.GaussianBlur(core, (3, 3), 0.8)

                # Concentric Alternaria bullseye rings inside the necrotic lesion
                rings = 0.5 + 0.5 * np.cos(r_map / (r_lesion * 0.21) * np.pi * 2.0)
                yellow_rgb = np.array([192.0, 178.0, 52.0], dtype=np.float32)
                dark_ring = np.array([58.0, 38.0, 22.0], dtype=np.float32)
                light_ring = np.array([128.0, 92.0, 48.0], dtype=np.float32)

                leaf = leaf * (1.0 - 0.55 * halo[..., None]) + 0.55 * halo[..., None] * yellow_rgb
                ring_rgb = rings[..., None] * dark_ring + (1.0 - rings[..., None]) * light_ring
                leaf = leaf * (1.0 - 0.90 * core[..., None]) + 0.90 * core[..., None] * ring_rgb

        elif class_idx == 2:
            # Late Blight: 1-2 large irregular water-soaked dark olive/charcoal blotches near margin
            margin_coords = np.argwhere((mask > 0.5) & (dist_norm < 0.38))
            pool = margin_coords if len(margin_coords) > 10 else leaf_coords
            n_patches = int(rng.integers(1, 3))
            noise_field = cv2.resize(
                rng.normal(0.0, 1.0, size=(size // 6, size // 6)).astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_CUBIC,
            )
            for _ in range(n_patches):
                py, px = pool[rng.integers(0, len(pool))]
                rad = rng.uniform(size * 0.16, size * 0.26)
                r_warp = np.sqrt((xx - px) ** 2 + (yy - py) ** 2) + noise_field * (size * 0.035)
                blotch = np.clip((rad - r_warp) / (size * 0.045), 0.0, 1.0)
                pale_rim = np.exp(-((r_warp - rad) ** 2) / (2.0 * (size * 0.025) ** 2)) * (mask > 0.5)

                water_soaked = np.array([52.0, 58.0, 38.0], dtype=np.float32)
                necrotic_center = np.array([38.0, 32.0, 24.0], dtype=np.float32)
                rim_rgb = np.array([156.0, 172.0, 118.0], dtype=np.float32)

                leaf = leaf * (1.0 - 0.55 * pale_rim[..., None]) + 0.55 * pale_rim[..., None] * rim_rgb
                patch_rgb = 0.55 * water_soaked + 0.45 * necrotic_center
                leaf = leaf * (1.0 - 0.88 * blotch[..., None]) + 0.88 * blotch[..., None] * patch_rgb

        elif class_idx == 3:
            # Yellow Leaf Curl (TYLCV): strong margin-to-center interveinal chlorosis while veins stay green
            chlorosis = np.clip(1.22 - 1.35 * dist_norm, 0.18, 0.96) * (1.0 - 0.72 * veins)
            mottle = cv2.resize(
                rng.uniform(0.75, 1.15, size=(size // 5, size // 5)).astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_CUBIC,
            )
            chlorosis = np.clip(chlorosis * mottle, 0.0, 0.95)
            yellow_curl_rgb = np.array([204.0, 192.0, 56.0], dtype=np.float32)
            cup_shadow = 0.82 + 0.24 * np.sin((xx - w * 0.5) / (w * 0.22))
            leaf = leaf * (1.0 - chlorosis[..., None]) + chlorosis[..., None] * yellow_curl_rgb
            leaf *= cup_shadow[..., None]

        elif class_idx == 4:
            # Bacterial Spot: 18-34 tiny scattered necrotic dark pinhead spots + subtle yellow pinpoint halos
            n_spots = int(rng.integers(18, 35))
            for _ in range(n_spots):
                sy, sx = leaf_coords[rng.integers(0, len(leaf_coords))]
                sr = rng.uniform(1.15, 2.35)
                r2 = (xx - sx) ** 2 + (yy - sy) ** 2
                halo = np.exp(-r2 / (2.0 * (sr * 1.9) ** 2))
                spot = np.exp(-r2 / (2.0 * (sr * 0.85) ** 2))
                halo_rgb = np.array([186.0, 176.0, 62.0], dtype=np.float32)
                spot_rgb = np.array([34.0, 26.0, 20.0], dtype=np.float32)
                leaf = leaf * (1.0 - 0.48 * halo[..., None]) + 0.48 * halo[..., None] * halo_rgb
                leaf = leaf * (1.0 - 0.92 * spot[..., None]) + 0.92 * spot[..., None] * spot_rgb

    # Realistic Egyptian harsh sunlight / canopy shadow gradient across entire frame
    gx = np.cos(rng.uniform(0, 2 * np.pi))
    gy = np.sin(rng.uniform(0, 2 * np.pi))
    illum = 1.0 + rng.uniform(0.14, 0.30) * (
        gx * (xx - w * 0.5) / (w * 0.5) + gy * (yy - h * 0.5) / (h * 0.5)
    )
    # Warm vs cool white-balance jitter across phone cameras
    wb = np.array(
        [rng.uniform(0.90, 1.12), rng.uniform(0.94, 1.06), rng.uniform(0.88, 1.12)],
        dtype=np.float32,
    )

    soft_mask = cv2.GaussianBlur(mask, (5, 5), 1.0)[..., None]
    # Drop shadow under leaf on soil
    shadow = np.roll(np.roll(soft_mask[..., 0], 3, axis=0), 3, axis=1)[..., None]
    composite = bg * (1.0 - 0.30 * shadow)
    composite = composite * (1.0 - soft_mask) + leaf * soft_mask
    composite = composite * illum[..., None] * wb[None, None, :]
    composite += rng.normal(0.0, 3.5, size=composite.shape).astype(np.float32)

    return np.clip(composite, 0, 255).astype(np.uint8)


def synthesize_botanical_pretext_tile(
    pattern_idx: int,
    rng: np.random.Generator,
    size: int = 64,
) -> np.ndarray:
    """
    Generate unlabelled/auxiliary general botanical texture tiles (6 pretext surface primitives)
    for self-supervised/pretext CNN backbone pretraining before transfer learning:
      0: parallel/branching fibrous ridges (venation primitive)
      1: concentric ring wavelets (ring-filter primitive)
      2: high-frequency micro-speckle fields (punctate primitive)
      3: broad low-frequency organic blotches (patch primitive)
      4: smooth dual-tone chromatic gradients (chlorosis primitive)
      5: granular mineral/soil clod noise (background clutter primitive)
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    base = np.array(
        [rng.uniform(60, 175), rng.uniform(75, 185), rng.uniform(45, 145)],
        dtype=np.float32,
    )
    tile = np.ones((size, size, 3), dtype=np.float32) * base

    if pattern_idx == 0:
        ang = rng.uniform(0, np.pi)
        proj = xx * np.cos(ang) + yy * np.sin(ang)
        stripes = np.exp(-(((proj % rng.uniform(7.0, 12.0)) - 4.0) ** 2) / 2.2)
        tile += stripes[..., None] * np.array([38.0, 44.0, 22.0], dtype=np.float32)
    elif pattern_idx == 1:
        for _ in range(int(rng.integers(2, 5))):
            cx, cy = rng.uniform(10, size - 10, size=2)
            r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            rad = rng.uniform(6.0, 13.0)
            rings = (0.5 + 0.5 * np.cos(r * 1.45)) * (r < rad)
            tile = tile * (1.0 - 0.65 * rings[..., None]) + rings[..., None] * np.array([55, 42, 28], dtype=np.float32)
    elif pattern_idx == 2:
        for _ in range(int(rng.integers(16, 30))):
            cx, cy = rng.uniform(3, size - 3, size=2)
            dot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rng.uniform(0.9, 1.8) ** 2))
            tile = tile * (1.0 - 0.85 * dot[..., None]) + dot[..., None] * np.array([30, 25, 22], dtype=np.float32)
    elif pattern_idx == 3:
        cx, cy = rng.uniform(14, size - 14, size=2)
        rad = rng.uniform(13.0, 22.0)
        blotch = np.clip((rad - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)) / 4.5, 0.0, 1.0)
        tile = tile * (1.0 - 0.8 * blotch[..., None]) + blotch[..., None] * np.array([45, 48, 34], dtype=np.float32)
    elif pattern_idx == 4:
        ang = rng.uniform(0, 2 * np.pi)
        grad = np.clip(0.5 + ((xx - size / 2) * np.cos(ang) + (yy - size / 2) * np.sin(ang)) / size, 0, 1)
        tile = tile * (1.0 - grad[..., None]) + grad[..., None] * np.array([205, 192, 62], dtype=np.float32)
    else:
        coarse = cv2.resize(
            rng.normal(0.0, 28.0, size=(size // 4, size // 4, 3)).astype(np.float32),
            (size, size),
            interpolation=cv2.INTER_CUBIC,
        )
        tile += coarse + rng.normal(0.0, 16.0, size=(size, size, 3)).astype(np.float32)

    tile += rng.normal(0.0, 5.0, size=tile.shape).astype(np.float32)
    return np.clip(tile, 0, 255).astype(np.uint8)


def compute_glcm_features(gray: np.ndarray, levels: int = 16) -> np.ndarray:
    """Compute classical GLCM co-occurrence texture statistics across 4 orientations."""
    q = np.clip((gray.astype(np.int32) * levels) // 256, 0, levels - 1)
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    ii, jj = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    diff = np.abs(ii - jj).astype(np.float32)
    diff_sq = (diff**2).astype(np.float32)

    feats = []
    for dy, dx in offsets:
        y0 = max(0, -dy)
        y1 = q.shape[0] - max(0, dy)
        x0 = max(0, -dx)
        x1 = q.shape[1] - max(0, dx)

        a = q[y0:y1, x0:x1].ravel()
        b = q[y0 + dy : y1 + dy, x0 + dx : x1 + dx].ravel()

        glcm = np.bincount(a * levels + b, minlength=levels * levels).reshape(levels, levels).astype(np.float32)
        glcm = glcm + glcm.T
        total = float(glcm.sum()) + 1e-8
        p = glcm / total

        contrast = float((p * diff_sq).sum())
        dissimilarity = float((p * diff).sum())
        homogeneity = float((p / (1.0 + diff_sq)).sum())
        energy = float(np.sqrt((p**2).sum()))

        mu_i = float((p * ii).sum())
        mu_j = float((p * jj).sum())
        std_i = float(np.sqrt(((ii - mu_i) ** 2 * p).sum())) + 1e-6
        std_j = float(np.sqrt(((jj - mu_j) ** 2 * p).sum())) + 1e-6
        corr = float((((ii - mu_i) * (jj - mu_j) * p).sum()) / (std_i * std_j))

        feats.extend([contrast, dissimilarity, homogeneity, energy, corr])

    return np.array(feats, dtype=np.float32)


def extract_classical_features(rgb_img: np.ndarray) -> np.ndarray:
    """Extract Week-11 Classical Baseline feature vector: HSV color histograms + GLCM texture."""
    resized = cv2.resize(rgb_img, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)

    h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()

    h_hist /= h_hist.sum() + 1e-8
    s_hist /= s_hist.sum() + 1e-8
    v_hist /= v_hist.sum() + 1e-8

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    glcm_feats = compute_glcm_features(gray, levels=16)

    return np.concatenate([h_hist, s_hist, v_hist, glcm_feats]).astype(np.float32)


def save_sample_inputs(images: np.ndarray, labels: np.ndarray, sample_dir: Path) -> list[Path]:
    """Save representative RGB leaf photos (one per disease class) to assets/sample_input/."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for cls_idx, cls_name in enumerate(DISEASE_CLASSES):
        matches = np.where(labels == cls_idx)[0]
        if len(matches) == 0:
            continue
        rgb = images[matches[0]]
        up = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC)
        slug = cls_name.lower().replace(" ", "_")
        out_path = sample_dir / f"sample_{cls_idx + 1}_{slug}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(up, cv2.COLOR_RGB2BGR))
        saved.append(out_path)
    return saved
