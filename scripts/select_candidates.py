from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from daicut_lora_plus.io_utils import save_dataframe
from daicut_lora_plus.selection import rank_all_candidates, select_best_candidates


def load_weights(path: str | None):
    if not path:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k.removeprefix("w_"): float(v) for k, v in payload.items() if k.startswith("w_")}


def main() -> None:
    parser = argparse.ArgumentParser(description="DCS-GS / ADCS-GS candidate selection.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--group-column", default="theme")
    parser.add_argument("--weights-json")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--output-dir", default="outputs/selection")
    args = parser.parse_args()

    frame = pd.read_csv(args.input_csv)
    weights = load_weights(args.weights_json)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ranked = rank_all_candidates(frame, args.group_column, weights)
    selected = select_best_candidates(frame, args.group_column, weights, top_k=args.top_k)
    save_dataframe(ranked, out / "ranked_candidates.csv")
    save_dataframe(selected, out / "selected_candidates.csv")
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()
