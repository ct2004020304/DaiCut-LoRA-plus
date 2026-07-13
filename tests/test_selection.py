import pandas as pd

from daicut_lora_plus.selection import select_best_candidates


def test_selects_best_per_theme():
    frame = pd.DataFrame(
        [
            {"theme": "a", "filename": "a1.png", "foreground_score": 1, "background_score": 1, "edge_score": 1, "skeleton_score": 1, "connectivity_score": 1, "symmetry_score": 1},
            {"theme": "a", "filename": "a2.png", "foreground_score": 0, "background_score": 0, "edge_score": 0, "skeleton_score": 0, "connectivity_score": 0, "symmetry_score": 0},
            {"theme": "b", "filename": "b1.png", "foreground_score": 0.8, "background_score": 0.8, "edge_score": 0.8, "skeleton_score": 0.8, "connectivity_score": 0.8, "symmetry_score": 0.8},
        ]
    )
    selected = select_best_candidates(frame, top_k=1)
    assert selected["filename"].tolist() == ["a1.png", "b1.png"]
