"""Tests for the single-feature vs three-feature RAGAS ablation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.filtering.single_feature_ablation import (
    ThresholdChoice,
    _point_metrics,
    evaluate_single_feature,
    select_threshold_youden,
)


def test_select_threshold_youden_perfect_separation() -> None:
    scores = [0.1, 0.2, 0.8, 0.9]
    labels = [0, 0, 1, 1]

    choice = select_threshold_youden(scores, labels)

    assert isinstance(choice, ThresholdChoice)
    assert choice.threshold == pytest.approx(0.8)
    assert choice.tpr == pytest.approx(1.0)
    assert choice.fpr == pytest.approx(0.0)
    assert choice.youden_j == pytest.approx(1.0)


def test_select_threshold_youden_needs_both_classes() -> None:
    with pytest.raises(ValueError, match="both classes"):
        select_threshold_youden([0.1, 0.5, 0.9], [1, 1, 1])


def test_point_metrics_mixed_confusion_matrix() -> None:
    y_true = [1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 1, 0, 1, 0]

    metrics = _point_metrics(y_true, y_pred)

    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["fpr"] == pytest.approx(1 / 3)


def test_point_metrics_no_negatives_fpr_is_zero() -> None:
    y_true = [1, 1]
    y_pred = [1, 1]

    metrics = _point_metrics(y_true, y_pred)

    assert metrics["fpr"] == pytest.approx(0.0)


def test_evaluate_single_feature_uses_train_threshold_on_test() -> None:
    train_scores = pd.Series([0.1, 0.2, 0.8, 0.9])
    y_train = pd.Series([0, 0, 1, 1])
    test_scores = pd.Series([0.15, 0.85, 0.95, 0.05])
    y_test = pd.Series([0, 1, 1, 0])

    result, choice = evaluate_single_feature(
        feature="faithfulness",
        train_scores=train_scores,
        y_train=y_train,
        test_scores=test_scores,
        y_test=y_test,
        run=1,
    )

    assert result.arm == "faithfulness_only"
    assert result.run == 1
    assert result.threshold == pytest.approx(choice.threshold)
    assert result.threshold == pytest.approx(0.8)
    assert result.accuracy == pytest.approx(1.0)
    assert result.fpr == pytest.approx(0.0)
    assert result.roc_auc == pytest.approx(1.0)


def test_evaluate_single_feature_imputes_with_train_median() -> None:
    train_scores = pd.Series([0.1, 0.2, 0.8, 0.9])
    y_train = pd.Series([0, 0, 1, 1])
    test_scores = pd.Series([np.nan, 0.85, 0.95, 0.05])
    y_test = pd.Series([0, 1, 1, 0])

    result, _choice = evaluate_single_feature(
        feature="faithfulness",
        train_scores=train_scores,
        y_train=y_train,
        test_scores=test_scores,
        y_test=y_test,
        run=2,
    )

    # Train median is 0.5, below the 0.8 threshold, so the NaN row is rejected
    # and matches its label of 0.
    assert result.accuracy == pytest.approx(1.0)
