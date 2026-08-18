"""
single_feature_ablation.py

Ablation answering a review question: is one RAGAS signal enough to filter
answers, or are all three needed?

Each single feature is given its best possible operating point (Youden's J on a
ROC curve fitted on train) and compared against the trained three-feature
classifier on the identical test split.

This module never calls RAGAS. It reads the precomputed feature tables written
by ``RagasFeatureExtractor`` (notebook 3.1).

Label convention:
    - 1 = accepted / faithful / grounded
    - 0 = rejected / hallucinated / unsupported
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

DEFAULT_FEATURE_COLS = ["faithfulness", "answer_relevancy", "context_relevancy"]
CLASSIFIER_ARM = "ragas_3feature_classifier"
METRIC_COLS = [
    "threshold",
    "roc_auc",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
]


@dataclass
class ThresholdChoice:
    """Operating point chosen on the ROC curve of a single score."""

    threshold: float
    tpr: float
    fpr: float
    youden_j: float


def select_threshold_youden(
    scores: Sequence[float],
    labels: Sequence[int],
) -> ThresholdChoice:
    """Pick the ROC operating point that maximizes Youden's J (TPR - FPR).

    Scores are never sign-flipped: a feature that separates worse than chance
    is reported as such rather than silently inverted.
    """
    scores_arr = np.asarray(scores, dtype=float)
    labels_arr = np.asarray(labels, dtype=int)

    if labels_arr.min() == labels_arr.max():
        raise ValueError(
            "Threshold selection needs both classes present; "
            f"got only label {int(labels_arr[0])}."
        )

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        labels_arr, scores_arr
    )
    youden_j = true_positive_rate - false_positive_rate
    best = int(np.argmax(youden_j))

    return ThresholdChoice(
        threshold=float(thresholds[best]),
        tpr=float(true_positive_rate[best]),
        fpr=float(false_positive_rate[best]),
        youden_j=float(youden_j[best]),
    )


def _point_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, float]:
    """Threshold-dependent metrics, including accepted-hallucination rate."""
    tn, fp, _fn, _tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    negatives = fp + tn

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / negatives) if negatives > 0 else 0.0,
    }


@dataclass
class ArmResult:
    """Test-set metrics for one comparison arm within one run."""

    run: int
    arm: str
    threshold: float
    roc_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    fpr: float


def evaluate_single_feature(
    feature: str,
    train_scores: pd.Series,
    y_train: pd.Series,
    test_scores: pd.Series,
    y_test: pd.Series,
    run: int,
) -> Tuple[ArmResult, ThresholdChoice]:
    """Threshold one feature on train, then score that threshold on test."""
    train_median = float(train_scores.median())
    train_filled = train_scores.fillna(train_median)
    test_filled = test_scores.fillna(train_median)

    choice = select_threshold_youden(train_filled, y_train)
    y_pred = (test_filled >= choice.threshold).astype(int)

    result = ArmResult(
        run=run,
        arm=f"{feature}_only",
        threshold=choice.threshold,
        roc_auc=float(roc_auc_score(y_test, test_filled)),
        **_point_metrics(y_test, y_pred),
    )
    return result, choice
