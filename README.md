# DaiCut-LoRA++

Reproducible research code for **DaiCut-LoRA++**, an adaptive structure-quality-guided framework for few-shot Dai paper-cut image generation.

## Implemented components

- V1/V2_clean dataset preparation
- Stable Diffusion 1.5 LoRA training and candidate generation
- Structural feature extraction
- Fixed DaiCut-Score (DCS)
- Adaptive DaiCut-Score (ADCS) weight learning
- DCS-GS / ADCS-GS candidate ranking and selection
- Human-evaluation aggregation and paired statistical analysis
- Ablation analysis, leave-one-out validation, and numerical reproduction

Chinese documentation: [README_zh.md](README_zh.md)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .
```

For LoRA training and image generation:

```bash
pip install -e ".[training]"
```

## Quick reproduction

```bash
python scripts/reproduce_paper_results.py
```

Expected approximate results:

| Method | Pearson | Spearman |
|---|---:|---:|
| Fixed DCS | 0.4228 | 0.3993 |
| ADCS-Pearson | 0.5963 | 0.2487 |
| ADCS-Spearman | 0.2790 | 0.6620 |

## Core formula

The fixed score is

```text
DCS = 0.15 SF + 0.15 SB + 0.15 SE + 0.10 SK + 0.20 SC + 0.25 SS
```

ADCS learns non-negative weights from human ratings:

```text
w* = argmax Corr(Xw, y)
subject to sum(w) = 1 and w >= 0
```

## Main commands

```bash
# Structural metrics and fixed DCS
python scripts/compute_metrics.py --input-dir images --output outputs/metrics.csv

# ADCS weight learning
python scripts/learn_adcs.py \
  --input-csv data/paper_results/adcs_image_level_data.csv \
  --step 0.05 --output-dir outputs/adcs --loocv

# Candidate selection
python scripts/select_candidates.py \
  --input-csv outputs/metrics.csv \
  --group-column theme \
  --weights-json outputs/adcs/adcs_pearson_weights.json \
  --output-dir outputs/selection
```

## Privacy and copyright

Do not publish copyrighted source artworks, model checkpoints, IP hashes, user agents, contact details, or unredacted human-evaluation logs. Only anonymized or aggregated research data are included in this repository.

## Citation

Update `CITATION.cff` with the final paper metadata before public release.
