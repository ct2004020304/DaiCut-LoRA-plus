from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from daicut_lora_plus.adcs import ablation_grid_search, fit_adcs_grid_search, leave_one_out_predictions
from daicut_lora_plus.io_utils import save_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Learn ADCS weights from image-level human evaluation.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--target", default="average_score")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--output-dir", default="outputs/adcs")
    parser.add_argument("--loocv", action="store_true")
    args = parser.parse_args()

    frame = pd.read_csv(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for objective in ("pearson", "spearman"):
        result = fit_adcs_grid_search(frame, frame[args.target], objective, args.step)
        results.append(result.as_dict())
        (output_dir / f"adcs_{objective}_weights.json").write_text(
            json.dumps(result.as_dict(), indent=2), encoding="utf-8"
        )
        ablation = ablation_grid_search(frame, args.target, objective, args.step)
        save_dataframe(ablation, output_dir / f"adcs_{objective}_ablation.csv")
        if args.loocv:
            loocv = leave_one_out_predictions(frame, args.target, objective, args.step)
            save_dataframe(loocv, output_dir / f"adcs_{objective}_loocv.csv")

    save_dataframe(pd.DataFrame(results), output_dir / "adcs_weight_search_summary.csv")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
