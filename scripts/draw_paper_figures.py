from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw compact SCI-style ADCS figures.")
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--ablation-csv", required=True)
    parser.add_argument("--output-dir", default="outputs/figures")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(args.summary_csv)
    ablation = pd.read_csv(args.ablation_csv)

    plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.dpi": 600})

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(summary["method"], summary["pearson"], marker="o", label="Pearson")
    ax.plot(summary["method"], summary["spearman"], marker="s", label="Spearman")
    ax.set_ylabel("Correlation with human ratings")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "correlation_comparison.png", bbox_inches="tight")
    fig.savefig(out / "correlation_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    value_col = "correlation" if "correlation" in ablation.columns else "pearson"
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ordered = ablation.sort_values(value_col)
    ax.barh(ordered["model"], ordered[value_col])
    ax.set_xlabel("Pearson correlation")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "adcs_ablation.png", bbox_inches="tight")
    fig.savefig(out / "adcs_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
