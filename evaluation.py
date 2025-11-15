from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def evaluate_predictions(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_scores: Iterable[float],
) -> Dict[str, float]:

    y_true = np.array(list(y_true))
    y_pred = np.array(list(y_pred))
    y_scores = np.array(list(y_scores))

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc_score(y_true, y_scores),
    }
    return metrics


def compute_confusion(y_true: Iterable[int], y_pred: Iterable[int]) -> np.ndarray:

    return confusion_matrix(list(y_true), list(y_pred))


def format_confusion_matrix(matrix: np.ndarray) -> str:

    tn, fp, fn, tp = matrix.ravel()
    header = "Confusion Matrix (rows = actual, cols = predicted)"
    body = (
        f"             Pred 0   Pred 1\n"
        f"Actual 0      {tn:6d}  {fp:6d}\n"
        f"Actual 1      {fn:6d}  {tp:6d}"
    )
    return f"{header}\n{body}"


def save_metrics_report(
    metrics: Dict[str, Dict[str, float]],
    destination: Path,
) -> Path:

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return destination


def save_predictions(
    texts: Iterable[str],
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_scores: Iterable[float],
    destination: Path,
) -> Path:

    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = zip(texts, y_true, y_pred, y_scores)
    with destination.open("w", encoding="utf-8") as f:
        f.write("comment_text,true_label,pred_label,score\n")
        for text, true, pred, score in rows:
            safe_text = (
                str(text)
                .replace("\n", " ")
                .replace("\r", " ")
                .replace('"', "'")
                .strip()
            )
            f.write(f"\"{safe_text}\",{true},{pred},{score:.6f}\n")
    return destination
