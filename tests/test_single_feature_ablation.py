"""Tests for the single-feature vs three-feature RAGAS ablation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.filtering.single_feature_ablation import (
    ThresholdChoice,
    _point_metrics,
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
