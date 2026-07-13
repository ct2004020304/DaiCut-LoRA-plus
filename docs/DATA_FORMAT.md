# Data formats

## Candidate metrics CSV

Required raw columns for DCS computation:

```text
foreground_ratio
background_cleanliness
edge_density
skeleton_length_ratio
component_count
largest_component_ratio
symmetry_score
```

Required normalized columns for ADCS learning and candidate selection:

```text
foreground_score
background_score
edge_score
skeleton_score
connectivity_score
symmetry_score
```

## Human-evaluation image-level CSV

Required target column:

```text
average_score
```

Optional metadata:

```text
image_id, theme, anonymous_group, method_key
```

## Raw human-evaluation records

The analysis script supports these rating dimensions:

```text
style_consistency
subject_clarity
paper_cut_feeling
structural_integrity
overall_aesthetic
```

Before publication, remove `ip_hash`, `user_agent`, comments containing personal information, and any direct identifiers.
