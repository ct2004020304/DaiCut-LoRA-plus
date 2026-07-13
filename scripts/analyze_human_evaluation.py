from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from daicut_lora_plus.evaluation import (
    aggregate_image_scores,
    correlation_report,
    paired_method_comparison,
    sanitize_human_evaluation,
)
from daicut_lora_plus.io_utils import save_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze anonymized human evaluation records.")
    parser.add_argument("--submissions", required=True)
    parser.add_argument("--mapping", help="CSV containing image_id and method_key")
    parser.add_argument("--image-level", help="CSV containing automatic score columns")
    parser.add_argument("--output-dir", default="outputs/human_evaluation")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.submissions)
    sanitized = sanitize_human_evaluation(raw)
    if args.mapping:
        mapping = pd.read_csv(args.mapping)
        keep = [c for c in ["image_id", "method_key"] if c in mapping.columns]
        sanitized = sanitized.merge(mapping[keep].drop_duplicates(), on="image_id", how="left")
    save_dataframe(sanitized, out / "sanitized_submissions.csv")
    image_summary = aggregate_image_scores(sanitized)
    save_dataframe(image_summary, out / "image_level_human_scores.csv")

    if "method_key" in sanitized.columns:
        comparison = paired_method_comparison(sanitized, "method_key")
        pd.DataFrame([comparison]).to_csv(out / "paired_comparison.csv", index=False)
        print(pd.DataFrame([comparison]).to_string(index=False))

    if args.image_level:
        image_level = pd.read_csv(args.image_level)
        score_cols = [c for c in ["Fixed_DCS", "ADCS_Pearson", "ADCS_SpearmanOpt"] if c in image_level]
        report = correlation_report(image_level, score_cols)
        save_dataframe(report, out / "correlation_report.csv")


if __name__ == "__main__":
    main()
