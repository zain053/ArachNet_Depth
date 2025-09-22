# viz.py
"""
Visualization helpers (grayscale depth panels with white separators):
- depth_to_gray_fixed: fixed [d_min, d_max] → grayscale uint8
- depth_to_gray_paper: contrast-stretched grayscale (ignoring zeros)
- save_triptych_gray: [RGB | white | GT_gray | white | Pred_gray]
- save_triptych_gray_paper: same layout but with paper-stretch on GT/Pred
"""

import os
import numpy as np
from PIL import Image  # use PIL to avoid matplotlib's auto-scaling/colormaps

def _ensure_uint8_rgb(img_float01: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image to uint8 [0,255] without auto-scaling.
    Accepts float in [0,1] or uint8. Returns HxWx3 uint8.
    """
    if img_float01.dtype == np.uint8:
        rgb = img_float01
    else:
        rgb = (np.clip(img_float01, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    # ensure 3 channels
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    elif rgb.ndim == 3 and rgb.shape[2] == 1:
        rgb = np.repeat(rgb, 3, axis=2)
    return rgb

def depth_to_gray_fixed(depth_map: np.ndarray, d_min: float = 0.0, d_max: float = 10.0) -> np.ndarray:
    """
    Map depth (meters) to grayscale [0,255] using a fixed range [d_min,d_max].
    Nearer (smaller depth) -> brighter (invert mapping).
    Returns HxW uint8.
    """
    d = np.asarray(depth_map, dtype=np.float32)
    d = np.clip(d, d_min, d_max)
    rng = max(d_max - d_min, 1e-6)
    g = 1.0 - (d - d_min) / rng  # invert so near is bright
    return (g * 255.0 + 0.5).astype(np.uint8)

def depth_to_gray_paper(depth_map: np.ndarray, ignore_zeros: bool = True) -> np.ndarray:
    """
    Contrast-stretched grayscale for paper figures; optionally ignores zeros for min/max.
    Nearer -> brighter (invert mapping). Returns HxW uint8.
    """
    d = np.asarray(depth_map, dtype=np.float32)
    if ignore_zeros:
        mask = d > 0
        if np.any(mask):
            # robust percentiles to reduce outlier influence
            vmin = float(np.percentile(d[mask], 1.0))
            vmax = float(np.percentile(d[mask], 99.0))
        else:
            return np.full(d.shape, 128, dtype=np.uint8)  # all zeros -> mid gray
    else:
        vmin = float(np.min(d))
        vmax = float(np.max(d))
        if vmax - vmin < 1e-6:
            return np.full(d.shape, 128, dtype=np.uint8)

    # normalize and invert
    x = (d - vmin) / (max(vmax - vmin, 1e-6))
    x = np.clip(x, 0.0, 1.0)
    return ( (1.0 - x) * 255.0 + 0.5 ).astype(np.uint8)

def _stack_gray_to_rgb(gray_u8: np.ndarray) -> np.ndarray:
    """HxW uint8 → HxW×3 uint8 (repeat) ; pass-through if already 3-channel uint8."""
    g = np.asarray(gray_u8)
    if g.ndim == 3 and g.shape[2] == 3:
        return g.astype(np.uint8, copy=False)
    return np.repeat(g[..., None].astype(np.uint8, copy=False), 3, axis=2)

def _white_sep(height: int, width: int = 4) -> np.ndarray:
    """Vertical white separator HxW×3 uint8."""
    return np.full((height, width, 3), 255, dtype=np.uint8)

def _save_rgb_u8(panel_rgb_u8: np.ndarray, out_path: str) -> None:
    """Save HxW×3 uint8 image with PIL (no auto-scaling)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(panel_rgb_u8).save(out_path)

def save_triptych_gray(rgb_float01_or_u8: np.ndarray,
                       pred_depth: np.ndarray,
                       gt_depth: np.ndarray,
                       out_path: str,
                       d_min: float = 0.0,
                       d_max: float = 10.0,
                       sep_width: int = 4):
    """
    Save: [ RGB(color) | white | GT(gray, fixed range) | white | Pred(gray, fixed range) ]
    """
    rgb_u8 = _ensure_uint8_rgb(rgb_float01_or_u8)
    H, _ = rgb_u8.shape[:2]

    gt_gray   = depth_to_gray_fixed(gt_depth, d_min, d_max)
    pred_gray = depth_to_gray_fixed(pred_depth, d_min, d_max)

    gt_rgb   = _stack_gray_to_rgb(gt_gray)
    pred_rgb = _stack_gray_to_rgb(pred_gray)
    sep      = _white_sep(H, sep_width)

    panel = np.hstack([rgb_u8, sep, gt_rgb, sep, pred_rgb]).astype(np.uint8, copy=False)
    _save_rgb_u8(panel, out_path)

def save_triptych_gray_paper(rgb_float01_or_u8: np.ndarray,
                             pred_depth: np.ndarray,
                             gt_depth: np.ndarray,
                             out_path: str,
                             sep_width: int = 4):
    """
    Save: [ RGB(color) | white | GT(gray, contrast-stretched) | white | Pred(gray, contrast-stretched) ]
    """
    rgb_u8 = _ensure_uint8_rgb(rgb_float01_or_u8)
    H, _ = rgb_u8.shape[:2]

    gt_gray   = depth_to_gray_paper(gt_depth, ignore_zeros=True)
    pred_gray = depth_to_gray_paper(pred_depth, ignore_zeros=True)

    gt_rgb   = _stack_gray_to_rgb(gt_gray)
    pred_rgb = _stack_gray_to_rgb(pred_gray)
    sep      = _white_sep(H, sep_width)

    panel = np.hstack([rgb_u8, sep, gt_rgb, sep, pred_rgb]).astype(np.uint8, copy=False)
    _save_rgb_u8(panel, out_path)
