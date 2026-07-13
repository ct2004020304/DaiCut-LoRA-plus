from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

from .preprocessing import SegmentationConfig, pil_to_rgb_array, segment_foreground


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def foreground_ratio(mask: np.ndarray) -> float:
    return float(mask.mean())


def background_cleanliness(rgb: np.ndarray, mask: np.ndarray, threshold: int = 245) -> float:
    """Fraction of non-foreground pixels that are close to white."""
    bg = ~mask
    if not np.any(bg):
        return 0.0
    pixels = rgb[bg]
    clean = np.all(pixels >= threshold, axis=1)
    return float(clean.mean())


def edge_density(rgb: np.ndarray, low: int = 80, high: int = 180) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, low, high)
    return float((edges > 0).mean())


def skeleton_metrics(mask: np.ndarray) -> tuple[int, float]:
    skeleton = skeletonize(mask)
    length = int(skeleton.sum())
    ratio = _safe_div(length, mask.size)
    return length, ratio


def connectivity_metrics(mask: np.ndarray, min_component_area: int = 16) -> tuple[int, float]:
    binary = (mask.astype(np.uint8) * 255)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_labels)]
    areas = [a for a in areas if a >= min_component_area]
    if not areas:
        return 0, 0.0
    total = sum(areas)
    return len(areas), float(max(areas) / total)


def bilateral_symmetry(mask: np.ndarray) -> float:
    """
    Compute bilateral symmetry as one minus the normalized XOR disagreement.

    The image is cropped to an even width. A value of 1 means perfect left-right symmetry.
    """
    h, w = mask.shape
    if w < 2:
        return 0.0
    if w % 2 == 1:
        mask = mask[:, :-1]
        w -= 1
    left = mask[:, : w // 2]
    right = np.fliplr(mask[:, w // 2 :])
    union = np.logical_or(left, right)
    if not np.any(union):
        return 0.0
    disagreement = np.logical_xor(left, right)
    return float(1.0 - disagreement[union].mean())


def extract_structural_metrics(
    image: Image.Image | np.ndarray,
    segmentation_config: SegmentationConfig | None = None,
    canny_low: int = 80,
    canny_high: int = 180,
) -> dict[str, float | int]:
    if isinstance(image, Image.Image):
        rgb = pil_to_rgb_array(image)
    else:
        rgb = np.asarray(image, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected an RGB image with shape H x W x 3.")

    config = segmentation_config or SegmentationConfig()
    mask = segment_foreground(rgb, config)
    sk_len, sk_ratio = skeleton_metrics(mask)
    comp_count, largest_ratio = connectivity_metrics(mask, config.min_component_area)

    return {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "foreground_ratio": foreground_ratio(mask),
        "background_cleanliness": background_cleanliness(rgb, mask, config.white_threshold),
        "edge_density": edge_density(rgb, canny_low, canny_high),
        "skeleton_length": sk_len,
        "skeleton_length_ratio": sk_ratio,
        "component_count": comp_count,
        "largest_component_ratio": largest_ratio,
        "symmetry_score": bilateral_symmetry(mask),
    }


def analyze_image(path: str | Path, **kwargs) -> dict[str, float | int | str]:
    path = Path(path)
    with Image.open(path) as image:
        result = extract_structural_metrics(image, **kwargs)
    return {"filename": path.name, "path": str(path), **result}
