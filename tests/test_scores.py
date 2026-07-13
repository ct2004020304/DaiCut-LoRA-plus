import pytest

from daicut_lora_plus.scores import compute_daicut_score, normalize_structural_features


def test_reported_dcs_row_is_reproduced():
    metrics = {
        "foreground_ratio": 0.6924,
        "background_cleanliness": 0.9941,
        "edge_density": 0.1143,
        "skeleton_length_ratio": 0.0561,
        "component_count": 1,
        "largest_component_ratio": 1.0,
        "symmetry_score": 0.7891,
    }
    score, components = compute_daicut_score(metrics)
    assert components["foreground_score"] == pytest.approx(0.9080)
    assert components["edge_score"] == pytest.approx(0.9641666667)
    assert components["skeleton_score"] == pytest.approx(0.8150)
    assert score == pytest.approx(0.908715)


def test_connectivity_penalizes_fragments():
    one = normalize_structural_features(
        {
            "foreground_ratio": 0.72,
            "background_cleanliness": 1.0,
            "edge_density": 0.11,
            "skeleton_length_ratio": 0.045,
            "component_count": 1,
            "largest_component_ratio": 1.0,
            "symmetry_score": 1.0,
        }
    )["connectivity_score"]
    many = normalize_structural_features(
        {
            "foreground_ratio": 0.72,
            "background_cleanliness": 1.0,
            "edge_density": 0.11,
            "skeleton_length_ratio": 0.045,
            "component_count": 4,
            "largest_component_ratio": 0.9,
            "symmetry_score": 1.0,
        }
    )["connectivity_score"]
    assert one == pytest.approx(1.0)
    assert many < one
