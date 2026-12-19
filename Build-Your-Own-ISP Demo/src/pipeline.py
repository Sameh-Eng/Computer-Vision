"""6-Stage Inspectable RAW Image Signal Processor (Malvar-He-Cutler Demosaic, WB Modes, CCM, sRGB Gamma)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np

from .utils import BLACK_LEVEL_14B, CAM_TO_RGB_CCM, SENSOR_NATIVE_GAINS, WHITE_LEVEL_14B


def demosaic_bilinear_rggb(cfa: np.ndarray) -> np.ndarray:
    H, W = cfa.shape
    mr = np.zeros((H, W), np.float32); mr[0::2, 0::2] = 1.0
    mg = np.zeros((H, W), np.float32); mg[0::2, 1::2] = 1.0; mg[1::2, 0::2] = 1.0
    mb = np.zeros((H, W), np.float32); mb[1::2, 1::2] = 1.0

    krb = np.array([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]], np.float32)
    kg = np.array([[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]], np.float32)
    R = cv2.filter2D(cfa * mr, -1, krb, borderType=cv2.BORDER_REFLECT)
    G = cv2.filter2D(cfa * mg, -1, kg, borderType=cv2.BORDER_REFLECT)
    B = cv2.filter2D(cfa * mb, -1, krb, borderType=cv2.BORDER_REFLECT)
    return np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)


def demosaic_malvar_he_cutler_rggb(cfa: np.ndarray) -> np.ndarray:
    """5x5 Gradient-Corrected Linear Demosaicing (Malvar, He, Cutler 2004) for RGGB Bayer."""
    H, W = cfa.shape
    # Kernels scaled by 1/8
    k_g_at_rb = np.array(
        [
            [0, 0, -1, 0, 0],
            [0, 0, 2, 0, 0],
            [-1, 2, 4, 2, -1],
            [0, 0, 2, 0, 0],
            [0, 0, -1, 0, 0],
        ],
        dtype=np.float32,
    ) / 8.0
    k_rb_at_g_h = np.array(
        [
            [0, 0, 0.5, 0, 0],
            [0, -1, 0, -1, 0],
            [-1, 4, 5, 4, -1],
            [0, -1, 0, -1, 0],
            [0, 0, 0.5, 0, 0],
        ],
        dtype=np.float32,
    ) / 8.0
    k_rb_at_g_v = k_rb_at_g_h.T
    k_rb_at_br = np.array(
        [
            [0, 0, -1.5, 0, 0],
            [0, 2, 0, 2, 0],
            [-1.5, 0, 6, 0, -1.5],
            [0, 2, 0, 2, 0],
            [0, 0, -1.5, 0, 0],
        ],
        dtype=np.float32,
    ) / 8.0

    g_rb = cv2.filter2D(cfa, -1, k_g_at_rb, borderType=cv2.BORDER_REFLECT)
    c_gh = cv2.filter2D(cfa, -1, k_rb_at_g_h, borderType=cv2.BORDER_REFLECT)
    c_gv = cv2.filter2D(cfa, -1, k_rb_at_g_v, borderType=cv2.BORDER_REFLECT)
    c_br = cv2.filter2D(cfa, -1, k_rb_at_br, borderType=cv2.BORDER_REFLECT)

    R = np.zeros((H, W), dtype=np.float32)
    G = np.zeros((H, W), dtype=np.float32)
    B = np.zeros((H, W), dtype=np.float32)

    # RGGB positions: (0,0)=R, (0,1)=Gr (R in row, B in col), (1,0)=Gb (B in row, R in col), (1,1)=B
    R[0::2, 0::2] = cfa[0::2, 0::2]
    R[0::2, 1::2] = c_gh[0::2, 1::2]
    R[1::2, 0::2] = c_gv[1::2, 0::2]
    R[1::2, 1::2] = c_br[1::2, 1::2]

    G[0::2, 1::2] = cfa[0::2, 1::2]
    G[1::2, 0::2] = cfa[1::2, 0::2]
    G[0::2, 0::2] = g_rb[0::2, 0::2]
    G[1::2, 1::2] = g_rb[1::2, 1::2]

    B[1::2, 1::2] = cfa[1::2, 1::2]
    B[1::2, 0::2] = c_gh[1::2, 0::2]
    B[0::2, 1::2] = c_gv[0::2, 1::2]
    B[0::2, 0::2] = c_br[0::2, 0::2]

    return np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)


def encode_srgb(lin_rgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB transfer curve."""
    x = np.clip(lin_rgb, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb[:, :, ::-1] * 255.0), 0, 255).astype(np.uint8)


@dataclass
class ISPStageOutputs:
    stages_bgr: Dict[str, np.ndarray]
    psnr_malvar_db: float
    psnr_bilinear_db: float
    psnr_phone_jpeg_db: float
    delta_e_isp: float
    delta_e_phone: float


def run_inspectable_isp(
    raw_u16: np.ndarray,
    gt_srgb_bgr: np.ndarray,
    phone_jpeg_bgr: np.ndarray,
    wb_mode: str = "Daylight_Calibrated",
) -> ISPStageOutputs:
    """Run all 6 ISP stages and return displayable BGR snapshots + PSNR & CIE76 Delta-E benchmarks."""
    # Stage 1: Raw 14-bit Bayer visualization (false-color RGGB tint + raw grayscale)
    raw_norm = np.clip(raw_u16.astype(np.float32) / WHITE_LEVEL_14B, 0.0, 1.0)
    s1_bgr = cv2.cvtColor((np.sqrt(raw_norm) * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # Stage 2: Black-level subtraction & linear [0..1] normalization
    lin_cfa = np.clip((raw_u16.astype(np.float32) - BLACK_LEVEL_14B) / (WHITE_LEVEL_14B - BLACK_LEVEL_14B), 0.0, 1.0)
    s2_bgr = cv2.cvtColor((lin_cfa * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # Stage 3: Demosaicing (Malvar-He-Cutler vs Bilinear ablation)
    dem_malvar = demosaic_malvar_he_cutler_rggb(lin_cfa)
    dem_bilin = demosaic_bilinear_rggb(lin_cfa)
    s3_bgr = np.clip(dem_malvar[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)

    # Stage 4: White Balance
    if wb_mode == "Gray_World":
        m = dem_malvar.mean(axis=(0, 1)) + 1e-6
        gains = np.array([m[1] / m[0], 1.0, m[1] / m[2]], dtype=np.float32)
    elif wb_mode == "White_Patch":
        p = np.percentile(dem_malvar, 99.2, axis=(0, 1)) + 1e-6
        gains = np.array([p[1] / p[0], 1.0, p[1] / p[2]], dtype=np.float32)
    else:
        gains = (1.0 / SENSOR_NATIVE_GAINS).astype(np.float32)

    wb_malvar = np.clip(dem_malvar * gains[None, None, :], 0.0, 1.0)
    wb_bilin = np.clip(dem_bilin * gains[None, None, :], 0.0, 1.0)
    s4_bgr = np.clip(wb_malvar[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)

    # Stage 5: 3x3 Color Correction Matrix (CCM)
    ccm_malvar = np.clip(np.einsum("ij,hwj->hwi", CAM_TO_RGB_CCM, wb_malvar), 0.0, 1.0)
    ccm_bilin = np.clip(np.einsum("ij,hwj->hwi", CAM_TO_RGB_CCM, wb_bilin), 0.0, 1.0)
    s5_bgr = np.clip(ccm_malvar[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)

    # Stage 6: sRGB Transfer Gamma Curve
    s6_bgr = encode_srgb(ccm_malvar)
    bilin_final_bgr = encode_srgb(ccm_bilin)

    def _psnr(img: np.ndarray) -> float:
        mse = float(np.mean((img.astype(np.float32) - gt_srgb_bgr.astype(np.float32)) ** 2))
        return float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-6)))

    def _delta_e(img: np.ndarray) -> float:
        lab1 = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab2 = cv2.cvtColor(gt_srgb_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        return float(np.mean(np.linalg.norm(lab1 - lab2, axis=-1)))

    return ISPStageOutputs(
        stages_bgr={
            "Stage 1: Raw 14-Bit Mosaic": s1_bgr,
            "Stage 2: Black-Level Linear": s2_bgr,
            "Stage 3: Malvar Demosaic": s3_bgr,
            "Stage 4: White Balanced": s4_bgr,
            "Stage 5: 3x3 CCM Linear": s5_bgr,
            "Stage 6: Final sRGB Gamma": s6_bgr,
        },
        psnr_malvar_db=_psnr(s6_bgr),
        psnr_bilinear_db=_psnr(bilin_final_bgr),
        psnr_phone_jpeg_db=_psnr(phone_jpeg_bgr),
        delta_e_isp=_delta_e(s6_bgr),
        delta_e_phone=_delta_e(phone_jpeg_bgr),
    )
