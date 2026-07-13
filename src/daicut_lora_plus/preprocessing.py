from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SegmentationConfig:
    white_threshold: int = 245
    saturation_threshold: float = 0.12
    min_component_area: int = 16
    morphology_kernel: int = 3


def pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def estimate_background_color(rgb: np.ndarray, border_width: int = 8) -> np.ndarray:
    """Estimate background color from border pixels using the channel-wise median."""
    h, w, _ = rgb.shape
    b = max(1, min(border_width, h // 4, w // 4))
    border = np.concatenate(
        [
            rgb[:b, :, :].reshape(-1, 3),
            rgb[-b:, :, :].reshape(-1, 3),
            rgb[:, :b, :].reshape(-1, 3),
            rgb[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(border, axis=0)


def segment_foreground(rgb: np.ndarray, config: SegmentationConfig | None = None) -> np.ndarray:
    """
    Segment a paper-cut foreground from a mostly light background.

    The mask combines an intensity rule and an HSV saturation rule, then removes tiny
    connected components. This is intentionally simple and reproducible.
    """
    config = config or SegmentationConfig()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.float32) / 255.0

    mask = (gray < config.white_threshold) | (saturation > config.saturation_threshold)
    mask_u8 = (mask.astype(np.uint8) * 255)

    k = max(1, int(config.morphology_kernel))
    kernel = np.ones((k, k), np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    cleaned = np.zeros_like(mask_u8)
    for idx in range(1, n_labels):
        if stats[idx, cv2.CC_STAT_AREA] >= config.min_component_area:
            cleaned[labels == idx] = 255
    return cleaned > 0


def foreground_visualization(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full_like(rgb, 255)
    out[mask] = rgb[mask]
    return out
