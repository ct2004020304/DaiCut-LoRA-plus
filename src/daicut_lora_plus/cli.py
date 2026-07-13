from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .adcs import fit_adcs_grid_search
from .io_utils import list_images, save_dataframe
from .metrics import analyze_image
from .scores import add_daicut_scores
from .selection import select_best_candidates


def metrics_main() -> None:
    parser = argparse.ArgumentParser(description="Compute DaiCut structural metrics and fixed DCS.")
    parser.add_argument("input_dir")
    parser.add_argument("output_csv")
    args = parser.parse_args()
    rows = [analyze_image(path) for path in list_images(args.input_dir)]
    result = add_daicut_scores(pd.DataFrame(rows))
    save_dataframe(result, args.output_csv)
    print(f"Saved {len(result)} rows to {args.output_csv}")


def adcs_main() -> None:
    parser = argparse.ArgumentParser(description="Learn ADCS weights from image-level human scores.")
    parser.add_argument("input_csv")
    parser.add_argument("--target", default="average_score")
    parser.add_argument("--objective", choices=["pearson", "spearman"], default="pearson")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--output", default="adcs_weights.json")
    args = parser.parse_args()
    frame = pd.read_csv(args.input_csv)
    result = fit_adcs_grid_search(frame, frame[args.target], args.objective, args.step)
    Path(args.output).write_text(json.dumps(result.as_dict(), indent=2), encoding="utf-8")
    print(json.dumps(result.as_dict(), indent=2))


def select_main() -> None:
    parser = argparse.ArgumentParser(description="Select top candidates using fixed DCS or learned ADCS weights.")
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    parser.add_argument("--group", default="theme")
    parser.add_argument("--weights-json")
    parser.add_argument("--top-k", type=int, default=1)
    args = parser.parse_args()
    frame = pd.read_csv(args.input_csv)
    weights = None
    if args.weights_json:
        payload = json.loads(Path(args.weights_json).read_text(encoding="utf-8"))
        weights = {
            key.removeprefix("w_"): value
            for key, value in payload.items()
            if key.startswith("w_")
        }
    selected = select_best_candidates(frame, args.group, weights, top_k=args.top_k)
    save_dataframe(selected, args.output_csv)
    print(f"Saved {len(selected)} selected rows to {args.output_csv}")
