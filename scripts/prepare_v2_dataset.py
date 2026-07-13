from __future__ import annotations

import argparse
from pathlib import Path

from daicut_lora_plus.dataset import build_filtered_dataset
from daicut_lora_plus.io_utils import save_dataframe


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the V2_clean dataset from manual review labels.")
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--review-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", default="outputs/v2_copy_report.csv")
    args = parser.parse_args()

    report = build_filtered_dataset(args.source_dir, args.review_csv, args.output_dir)
    save_dataframe(report, args.report)
    copied = int((report["status"] == "copied").sum()) if not report.empty else 0
    print(f"Copied {copied} images into {args.output_dir}")


if __name__ == "__main__":
    main()
