from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr, spearmanr

from daicut_lora_plus.adcs import ablation_grid_search, fit_adcs_grid_search, score_with_weights
from daicut_lora_plus.io_utils import save_dataframe
from daicut_lora_plus.scores import DEFAULT_FIXED_WEIGHTS, FEATURE_COLUMNS


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "paper_results"
    output_dir = root / "outputs" / "reproduction"
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(data_dir / "adcs_image_level_data.csv")
    target = frame["average_score"]

    fixed_prediction = score_with_weights(frame[FEATURE_COLUMNS], DEFAULT_FIXED_WEIGHTS)
    fixed_pearson = float(pearsonr(fixed_prediction, target).statistic)
    fixed_spearman = float(spearmanr(fixed_prediction, target).statistic)

    pearson_result = fit_adcs_grid_search(frame[FEATURE_COLUMNS], target, "pearson", 0.05)
    spearman_result = fit_adcs_grid_search(frame[FEATURE_COLUMNS], target, "spearman", 0.05)

    summary = pd.DataFrame(
        [
            {
                "method": "Fixed DCS",
                "pearson": fixed_pearson,
                "spearman": fixed_spearman,
                **{f"w_{k}": v for k, v in DEFAULT_FIXED_WEIGHTS.items()},
            },
            {
                "method": "ADCS-Pearson",
                "pearson": pearson_result.correlation,
                "spearman": float(
                    spearmanr(score_with_weights(frame[FEATURE_COLUMNS], pearson_result.weights), target).statistic
                ),
                **{f"w_{k}": v for k, v in pearson_result.weights.items()},
            },
            {
                "method": "ADCS-Spearman",
                "pearson": float(
                    pearsonr(score_with_weights(frame[FEATURE_COLUMNS], spearman_result.weights), target).statistic
                ),
                "spearman": spearman_result.correlation,
                **{f"w_{k}": v for k, v in spearman_result.weights.items()},
            },
        ]
    )
    save_dataframe(summary, output_dir / "reproduced_adcs_summary.csv")
    ablation = ablation_grid_search(frame, "average_score", "pearson", 0.05)
    save_dataframe(ablation, output_dir / "reproduced_ablation.csv")

    print(summary.to_string(index=False))
    print("\nExpected approximate values:")
    print("Fixed DCS: Pearson 0.4228, Spearman 0.3993")
    print("ADCS-Pearson: Pearson 0.5963")
    print("ADCS-Spearman: Spearman 0.6620")


if __name__ == "__main__":
    main()
