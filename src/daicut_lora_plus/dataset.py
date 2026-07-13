from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from .io_utils import IMAGE_SUFFIXES


def detect_filename_column(frame: pd.DataFrame) -> str:
    candidates = ["filename", "file", "image", "image_name", "path"]
    for col in candidates:
        if col in frame.columns:
            return col
    raise ValueError(f"Could not detect filename column. Available columns: {frame.columns.tolist()}")


def detect_decision_column(frame: pd.DataFrame) -> str:
    candidates = ["decision", "review", "quality_label", "selected", "status", "人工复核"]
    for col in candidates:
        if col in frame.columns:
            return col
    raise ValueError(f"Could not detect decision column. Available columns: {frame.columns.tolist()}")


def build_filtered_dataset(
    source_dir: str | Path,
    review_csv: str | Path,
    output_dir: str | Path,
    accepted_labels: tuple[str, ...] = ("yes", "1", "true", "selected", "通过"),
    copy_captions: bool = True,
) -> pd.DataFrame:
    """Build V2_clean from a manually reviewed CSV without modifying the source data."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    review = pd.read_csv(review_csv)
    filename_col = detect_filename_column(review)
    decision_col = detect_decision_column(review)
    accepted = {x.lower() for x in accepted_labels}
    selected = review[review[decision_col].astype(str).str.strip().str.lower().isin(accepted)].copy()

    records = []
    for _, row in selected.iterrows():
        name = Path(str(row[filename_col])).name
        src = source_dir / name
        if not src.exists():
            matches = list(source_dir.rglob(name))
            if not matches:
                records.append({"filename": name, "status": "missing"})
                continue
            src = matches[0]
        dst = output_dir / src.name
        shutil.copy2(src, dst)
        if copy_captions:
            caption = src.with_suffix(".txt")
            if caption.exists():
                shutil.copy2(caption, output_dir / caption.name)
        records.append({"filename": name, "status": "copied", "source": str(src), "target": str(dst)})
    return pd.DataFrame(records)
