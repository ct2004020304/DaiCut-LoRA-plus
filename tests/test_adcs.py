from pathlib import Path

import pandas as pd
import pytest

from daicut_lora_plus.adcs import fit_adcs_grid_search


def test_adcs_reproduces_reported_pearson_weights():
    root = Path(__file__).resolve().parents[1]
    frame = pd.read_csv(root / "data/paper_results/adcs_image_level_data.csv")
    result = fit_adcs_grid_search(frame, frame["average_score"], objective="pearson", step=0.05)
    assert result.correlation == pytest.approx(0.59627858, abs=1e-6)
    assert result.weights["foreground_score"] == pytest.approx(0.20)
    assert result.weights["connectivity_score"] == pytest.approx(0.35)
    assert result.weights["symmetry_score"] == pytest.approx(0.45)


def test_adcs_reproduces_reported_spearman():
    root = Path(__file__).resolve().parents[1]
    frame = pd.read_csv(root / "data/paper_results/adcs_image_level_data.csv")
    result = fit_adcs_grid_search(frame, frame["average_score"], objective="spearman", step=0.05)
    assert result.correlation == pytest.approx(0.6620, abs=5e-4)
