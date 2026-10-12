"""Small dependency-free metrics for risk prediction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


def _binary_auc(y: np.ndarray, score: np.ndarray) -> float:
    positive = y == 1
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_score[end] == sorted_score[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    rank_sum = ranks[positive].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _average_precision(y: np.ndarray, score: np.ndarray) -> float:
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    positives = (y[order] == 1).astype(np.float64)
    precision = np.cumsum(positives) / np.arange(1, len(y) + 1)
    return float((precision * positives).sum() / n_pos)


def classification_metrics(labels: torch.Tensor, probabilities: torch.Tensor, positive_class: int = 1) -> dict[str, Any]:
    known = labels >= 0
    y = labels[known].detach().cpu().numpy().astype(np.int64)
    probs = probabilities[known].detach().float().cpu().numpy()
    if len(y) == 0:
        return {"count": 0, "auroc": None, "auprc": None, "macro_f1": None, "risk_recall": None}
    prediction = probs.argmax(axis=-1)
    classes = probs.shape[-1]
    f1s = []
    for c in range(classes):
        tp = int(((prediction == c) & (y == c)).sum())
        fp = int(((prediction == c) & (y != c)).sum())
        fn = int(((prediction != c) & (y == c)).sum())
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    per_class_auc = [_binary_auc((y == c).astype(np.int64), probs[:, c]) for c in range(classes)]
    per_class_ap = [_average_precision((y == c).astype(np.int64), probs[:, c]) for c in range(classes)]
    valid_auc = [v for v in per_class_auc if math.isfinite(v)]
    valid_ap = [v for v in per_class_ap if math.isfinite(v)]
    risk = y == positive_class
    risk_recall = float(((prediction == positive_class) & risk).sum() / max(1, risk.sum()))
    return {
        "count": len(y),
        "auroc": float(np.mean(valid_auc)) if valid_auc else None,
        "auprc": float(np.mean(valid_ap)) if valid_ap else None,
        "macro_f1": float(np.mean(f1s)),
        "risk_recall": risk_recall,
    }
