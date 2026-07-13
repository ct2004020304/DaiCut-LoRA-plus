import numpy as np
from PIL import Image, ImageDraw

from daicut_lora_plus.metrics import extract_structural_metrics


def test_symmetric_shape_has_high_symmetry():
    image = Image.new("RGB", (128, 128), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((32, 24, 96, 104), fill=(200, 0, 0))
    metrics = extract_structural_metrics(image)
    assert metrics["foreground_ratio"] > 0.1
    assert metrics["component_count"] == 1
    assert metrics["symmetry_score"] > 0.95


def test_fragmented_shape_has_multiple_components():
    image = Image.new("RGB", (128, 128), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 20, 40, 60), fill=(200, 0, 0))
    draw.rectangle((85, 70, 115, 110), fill=(200, 0, 0))
    metrics = extract_structural_metrics(image)
    assert metrics["component_count"] == 2
    assert metrics["largest_component_ratio"] < 1.0
