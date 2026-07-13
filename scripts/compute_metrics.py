from __future__ import annotations

import argparse

import pandas as pd

from daicut_lora_plus.io_utils import list_images, save_dataframe
from daicut_lora_plus.metrics import analyze_image
from daicut_lora_plus.scores import add_daicut_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute structural metrics and fixed DaiCut-Score.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", default="outputs/metrics_with_dcs.csv")
    args = parser.parse_args()

    images = list_images(args.input_dir)
    if not images:
        raise SystemExit(f"No images found in {args.input_dir}")
    rows = [analyze_image(path) for path in images]
    result = add_daicut_scores(pd.DataFrame(rows))
    save_dataframe(result, args.output)
    print(f"Processed {len(result)} images -> {args.output}")


if __name__ == "__main__":
    main()
