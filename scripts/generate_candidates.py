from __future__ import annotations

import argparse
import json
from pathlib import Path

from daicut_lora_plus.generation import generate_candidate_pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a theme-organized candidate pool.")
    parser.add_argument("--base-model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--lora-path", required=True)
    parser.add_argument("--prompts-json", required=True, help='JSON object: {"theme": "prompt"}')
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--candidates-per-theme", type=int, default=16)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-scale", type=float, default=0.8)
    args = parser.parse_args()

    prompts = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    generate_candidate_pool(
        base_model=args.base_model,
        lora_path=args.lora_path,
        prompts=prompts,
        output_dir=args.output_dir,
        candidates_per_prompt=args.candidates_per_theme,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        lora_scale=args.lora_scale,
    )


if __name__ == "__main__":
    main()
