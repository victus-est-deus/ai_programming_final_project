from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

TOXIC_LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


@dataclass
class DatasetSplits:

    x_train: pd.Series
    x_test: pd.Series
    y_train: pd.Series
    y_test: pd.Series


def load_dataset(
    csv_path: Path,
    sample_size: Optional[int] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Could not find dataset at {csv_path}. "
            "Make sure the Kaggle files are placed in the data/ directory."
        ) from exc

    if "comment_text" not in df.columns:
        raise ValueError("Input CSV must contain a 'comment_text' column.")

    missing_labels = [col for col in TOXIC_LABELS if col not in df.columns]
    if missing_labels:
        raise ValueError(
            f"Dataset must contain the toxicity labels. Missing: {missing_labels}"
        )

    df["comment_text"] = df["comment_text"].fillna(" ")
    df["label"] = (df[TOXIC_LABELS].sum(axis=1) > 0).astype(int)

    if sample_size:
        if sample_size <= 0:
            raise ValueError("sample_size must be a positive integer.")
        if sample_size < len(df):
            df = df.sample(n=sample_size, random_state=random_state)

    return df[["comment_text", "label"]].reset_index(drop=True)


def create_splits(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetSplits:

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    x_train, x_test, y_train, y_test = train_test_split(
        df["comment_text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )

    return DatasetSplits(
        x_train=x_train.reset_index(drop=True),
        x_test=x_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )


def dataset_overview(df: pd.DataFrame) -> Dict[str, float]:

    total = len(df)
    positives = int(df["label"].sum())
    negatives = total - positives
    imbalance_ratio = positives / max(negatives, 1)

    return {
        "records": total,
        "positives": positives,
        "negatives": negatives,
        "positive_rate": positives / total if total else 0.0,
        "imbalance_ratio": imbalance_ratio,
    }
