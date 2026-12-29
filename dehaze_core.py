"""Pure image-processing utilities for dark-channel dehazing and heatmaps."""
from __future__ import annotations

import cv2
import numpy as np


def rescale(frame: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Resize a frame proportionally, clamping dimensions to at least 1x1."""
    if frame is None or frame.size == 0:
        raise ValueError("frame must be a non-empty image array")
    width = max(1, int(frame.shape[1] * scale))
    height = max(1, int(frame.shape[0] * scale))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def dehaze(im: np.ndarray, omega: float = 0.7, t0: float = 0.1, radius: int = 7) -> np.ndarray:
    """Dark-channel prior dehazing with safe guards against empty/black frames."""
    if im is None or im.ndim != 3 or im.shape[2] != 3:
        raise ValueError("im must be an HxWx3 BGR image array")
    norm = im.astype(np.float64) / 255.0
    h, w, _ = norm.shape

    dark = np.min(norm, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 2 * radius + 1))
    dark = cv2.erode(dark, kernel)

    num = max(1, int(h * w * 0.001))
    flat_dark = dark.ravel()
    threshold = np.partition(flat_dark, -num)[-num]
    bright_pixels = norm[dark >= threshold]
    light = np.mean(bright_pixels, axis=0) if bright_pixels.size else np.array([1.0, 1.0, 1.0])
    light_max = max(float(light.max()), 1e-6)

    transmission = 1.0 - omega * (norm.min(axis=2) / light_max)
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        guide = (norm * 255.0).astype(np.uint8)
        refined = cv2.ximgproc.guidedFilter(guide, (np.clip(transmission, 0.0, 1.0) * 255.0).astype(np.uint8), 60, 0.001) / 255.0
    else:
        refined = cv2.GaussianBlur(transmission.astype(np.float32), (15, 15), 0).astype(np.float64)

    t = np.clip(refined, t0, 1.0)[:, :, np.newaxis]
    light_clipped = np.clip(light, 0.0, 1.0)
    dst = (norm - light_clipped) / t + light_clipped
    return np.clip(dst * 255.0, 0, 255).astype(np.uint8)


def normalize_heatmap(acc: np.ndarray) -> np.ndarray:
    """Safely normalize an accumulator grid into an 8-bit heatmap (0..255)."""
    lo = float(acc.min())
    hi = float(acc.max())
    if hi - lo <= 1e-9:
        return np.zeros(acc.shape[:2], dtype=np.uint8)
    scaled = ((acc - lo) / (hi - lo)) * 255.0
    return cv2.GaussianBlur(np.clip(scaled, 0, 255).astype(np.uint8), (5, 5), 0)


def compute_blind_spot_sectors(frame_width: int) -> tuple[int, int]:
    """Divide frame width into left / center / right thirds."""
    w = max(3, int(frame_width))
    return w // 3, (2 * w) // 3
