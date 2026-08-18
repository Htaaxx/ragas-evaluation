"""Tests for the single-feature vs three-feature RAGAS ablation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.filtering.single_feature_ablation import (
    ThresholdChoice,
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
