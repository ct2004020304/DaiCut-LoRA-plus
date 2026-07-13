# Algorithms

## 1. Structural feature extraction

Each candidate image is converted into a foreground mask. The code then computes:

- foreground ratio
- background cleanliness
- edge density
- skeleton length ratio
- connected-component count
- largest connected-component ratio
- bilateral symmetry

## 2. Fixed DaiCut-Score

The raw measurements are transformed into six normalized components:

```text
SF = clip(1 - |foreground_ratio - 0.72| / 0.30)
SB = background_cleanliness
SE = clip(1 - |edge_density - 0.11| / 0.12)
SK = clip(1 - |skeleton_length_ratio - 0.045| / 0.060)
SC = largest_component_ratio * exp[-0.20(component_count - 1)]
SS = symmetry_score
```

The score is:

```text
DCS = 0.15 SF + 0.15 SB + 0.15 SE + 0.10 SK + 0.20 SC + 0.25 SS
```

## 3. Adaptive DaiCut-Score

For feature matrix `X` and image-level mean human scores `y`, ADCS searches a simplex grid:

```text
w* = argmax Corr(Xw, y)
subject to w_j >= 0 and sum_j w_j = 1
```

At step 0.05 and six features, the implementation evaluates 53,130 weight vectors.

## 4. DCS-GS and ADCS-GS

Candidates are grouped by prompt/theme, scored, ranked, and the highest-ranked image is returned. DCS-GS uses fixed weights; ADCS-GS uses learned weights.

## 5. Complexity

Let `N` be the number of images, `d=6` the feature dimension, and `M` the number of weight vectors.

- ADCS grid search: `O(MNd)` time and `O(Nd)` memory.
- Candidate scoring and top-1 selection: `O(Nd + N)` time.
- Full ranking: `O(Nd + N log N)` time.
