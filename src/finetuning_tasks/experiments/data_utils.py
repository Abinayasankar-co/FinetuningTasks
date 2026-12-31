"""Shared data loading and evaluation helpers for all experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

DATA_PATH = Path("/workspace/data/input/ecommerceDataset.csv")
MODEL_ROOT = Path("/workspace/data/model")
OUTPUT_ROOT = Path("/workspace/data/outputs")

LABELS = ["Books", "Clothing & Accessories", "Electronics", "Household"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}


def load_raw_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load ecommerceDataset.csv (no header row: [label, text])."""
    df = pd.read_csv(data_path, header=None, names=["label", "text"])
    df = df.dropna(subset=["label", "text"]).copy()
    df["label"] = df["label"].astype(str).str.strip()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[(df["text"].str.len() > 0) & (df["label"].isin(LABELS))].copy()
    return df.reset_index(drop=True)


def load_experiment_dataset(
    data_path: Path = DATA_PATH,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Load, clean, and optionally deduplicate the labeled experiment dataset."""
    df = load_raw_dataset(data_path)
    if deduplicate:
        # Remove conflicting labels on identical text, then exact duplicates to avoid leakage
        conflict_texts = df.groupby("text")["label"].nunique()
        clean_texts = conflict_texts[conflict_texts == 1].index
        df = df[df["text"].isin(clean_texts)].drop_duplicates(subset=["text"]).reset_index(drop=True)

    df["label_id"] = df["label"].map(LABEL2ID)
    if df.empty:
        raise ValueError(f"No supported labeled rows found in dataset: {data_path}")
    return df.reset_index(drop=True)


def save_evaluation(
    experiment_name: str,
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    output_dir: Path,
) -> dict:
    """Save only the held-out macro-F1 score."""
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    macro_f1 = float(
        f1_score(
            y_true_arr,
            y_pred_arr,
            labels=list(range(len(LABELS))),
            average="macro",
        )
    )

    metrics = {
        "experiment": experiment_name,
        "macro_f1": round(macro_f1, 5),
    }

    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
