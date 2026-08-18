"""Tests for the single-feature vs three-feature RAGAS ablation."""

from __future__ import annotations

from pathlib import Path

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


def test_select_threshold_youden_rejects_sign_flip_for_worse_than_chance() -> None:
    import math

    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [0, 0, 1, 1]

    choice = select_threshold_youden(scores, labels)

    assert math.isfinite(choice.threshold)
    assert choice.threshold == pytest.approx(0.1)
    assert choice.tpr == pytest.approx(1.0)
    assert choice.fpr == pytest.approx(1.0)
    assert choice.youden_j == pytest.approx(0.0)


def test_select_threshold_youden_needs_both_classes() -> None:
    with pytest.raises(ValueError, match="both classes"):
        select_threshold_youden([0.1, 0.5, 0.9], [1, 1, 1])


def test_select_threshold_youden_rejects_empty_labels() -> None:
    with pytest.raises(ValueError, match="empty label array"):
        select_threshold_youden([], [])


def test_resolve_feature_paths_rejects_n_runs_below_one() -> None:
    from src.filtering.single_feature_ablation import resolve_feature_paths

    with pytest.raises(ValueError, match=r"n_runs must be at least 1, got 0"):
        resolve_feature_paths("/fake/path", n_runs=0)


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

    # Distinguishes train median from test median, but not removal of imputation.
    assert result.accuracy == pytest.approx(1.0)


def test_evaluate_single_feature_imputation_affects_accept_decision() -> None:
    train_scores = pd.Series([0.2, 0.8, 0.85, 0.9, 0.95])
    y_train = pd.Series([0, 1, 1, 1, 1])
    test_scores = pd.Series([np.nan, 0.1])
    y_test = pd.Series([1, 0])

    result, choice = evaluate_single_feature(
        feature="faithfulness",
        train_scores=train_scores,
        y_train=y_train,
        test_scores=test_scores,
        y_test=y_test,
        run=3,
    )

    # Train median is 0.85, above threshold 0.8, so imputed NaN is accepted.
    assert choice.threshold == pytest.approx(0.8)
    assert result.recall == pytest.approx(1.0)
    assert result.accuracy == pytest.approx(1.0)


def _write_feature_file(path: Path, n_rows: int = 200, seed: int = 0) -> None:
    """Write a synthetic RAGAS feature table with the production schema."""
    rng = np.random.default_rng(seed)
    half = n_rows // 2
    labels = np.array([1] * half + [0] * half)
    faithfulness = np.where(
        labels == 1,
        rng.uniform(0.6, 1.0, n_rows),
        rng.uniform(0.0, 0.5, n_rows),
    )
    answer_relevancy = np.where(
        labels == 1,
        rng.uniform(0.4, 1.0, n_rows),
        rng.uniform(0.2, 0.8, n_rows),
    )
    pd.DataFrame(
        {
            "id": [f"q_{i}" for i in range(n_rows)],
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "context_relevancy": rng.uniform(0.0, 1.0, n_rows),
            "label": labels,
            "dataset": "synthetic",
        }
    ).to_csv(path, index=False)


def test_ablation_threshold_comes_from_train_split_only(tmp_path: Path) -> None:
    from sklearn.model_selection import train_test_split

    from src.filtering.single_feature_ablation import (
        DEFAULT_FEATURE_COLS,
        run_single_feature_ablation,
    )

    path = tmp_path / "features_1.csv"
    _write_feature_file(path)
    df = pd.read_csv(path)
    X_train, _X_test, y_train, _y_test = train_test_split(
        df[DEFAULT_FEATURE_COLS],
        df["label"].astype(int),
        test_size=0.2,
        random_state=42,
    )
    expected = select_threshold_youden(X_train["faithfulness"], y_train)

    result = run_single_feature_ablation([path])

    record = next(
        r for r in result.thresholds if r["arm"] == "faithfulness_only"
    )
    assert record["run"] == 1
    assert record["threshold"] == pytest.approx(expected.threshold)


def test_ablation_classifier_beats_weak_informative_feature(tmp_path: Path) -> None:
    from src.filtering.single_feature_ablation import run_single_feature_ablation

    path = tmp_path / "features_1.csv"
    _write_feature_file(path)

    result = run_single_feature_ablation([path])
    by_arm = result.per_run_df.set_index("arm")["f1"]

    assert by_arm["ragas_3feature_classifier"] > by_arm["answer_relevancy_only"]


def test_ablation_rejects_missing_columns(tmp_path: Path) -> None:
    from src.filtering.single_feature_ablation import run_single_feature_ablation

    path = tmp_path / "features_1.csv"
    _write_feature_file(path)
    pd.read_csv(path).drop(columns=["answer_relevancy"]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="answer_relevancy"):
        run_single_feature_ablation([path])


def test_resolve_feature_paths_reports_missing_file(tmp_path: Path) -> None:
    from src.filtering.single_feature_ablation import resolve_feature_paths

    _write_feature_file(tmp_path / "merged_ragas_features_1.csv")

    with pytest.raises(FileNotFoundError, match="merged_ragas_features_2.csv"):
        resolve_feature_paths(tmp_path, n_runs=2)


def test_save_ablation_results_writes_three_files(tmp_path: Path) -> None:
    from src.filtering.single_feature_ablation import (
        resolve_feature_paths,
        run_single_feature_ablation,
        save_ablation_results,
    )

    for run in range(1, 4):
        _write_feature_file(
            tmp_path / f"merged_ragas_features_{run}.csv", seed=run
        )
    paths = resolve_feature_paths(tmp_path, n_runs=3)
    result = run_single_feature_ablation(paths)

    output_dir = tmp_path / "ablation"
    written = save_ablation_results(result, output_dir)

    assert set(written) == {"per_run", "summary", "thresholds"}
    for path in written.values():
        assert path.exists()
    assert len(pd.read_csv(written["per_run"])) == 18
    assert len(pd.read_csv(written["summary"])) == 6


def test_curve_diagnostics_perfect_separation() -> None:
    from src.filtering.single_feature_ablation import _curve_diagnostics

    y_true = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]

    diagnostics = _curve_diagnostics(y_true, scores)

    assert diagnostics["recall_at_fpr"] == pytest.approx(1.0)
    assert diagnostics["partial_auc"] == pytest.approx(1.0)


def test_curve_diagnostics_recall_capped_by_fpr_budget() -> None:
    from src.filtering.single_feature_ablation import _curve_diagnostics

    # Ten negatives and ten positives. The top four scores are positives, then
    # one negative outranks the remaining six positives. Allowing 10% FPR (one
    # of ten negatives) therefore admits at most those four positives.
    y_true = [1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1] + [0] * 9
    scores = [1.0, 0.99, 0.98, 0.97, 0.96, 0.5, 0.49, 0.48, 0.47, 0.46, 0.45]
    scores += [0.4, 0.39, 0.38, 0.37, 0.36, 0.35, 0.34, 0.33, 0.32]

    diagnostics = _curve_diagnostics(y_true, scores, recall_at_fpr=0.0)

    assert diagnostics["recall_at_fpr"] == pytest.approx(4 / 10)


def test_curve_diagnostics_partial_auc_compresses_below_chance() -> None:
    from src.filtering.single_feature_ablation import _curve_diagnostics

    # Scores are perfectly inverted, so the arm is as bad as an arm can be.
    # McClish standardization still reports barely under 0.5 — its lower bound
    # at max_fpr=0.05 is about 0.487 — so partial_auc cannot express how much
    # worse than chance an arm is. That is why full-range roc_auc stays the
    # headline for the two features that score below 0.5.
    y_true = [0, 0, 1, 1]
    scores = [0.9, 0.8, 0.2, 0.1]

    diagnostics = _curve_diagnostics(y_true, scores)

    assert 0.48 < diagnostics["partial_auc"] < 0.5
    assert diagnostics["recall_at_fpr"] == pytest.approx(0.0)


def test_arm_result_carries_diagnostics() -> None:
    from src.filtering.single_feature_ablation import METRIC_COLS, _arm_result

    result = _arm_result(
        run=1,
        arm="demo_only",
        threshold=0.5,
        y_test=pd.Series([0, 0, 1, 1]),
        test_scores=pd.Series([0.1, 0.2, 0.8, 0.9]),
    )

    assert result.arm == "demo_only"
    assert result.roc_auc == pytest.approx(1.0)
    assert result.recall_at_fpr == pytest.approx(1.0)
    assert result.partial_auc == pytest.approx(1.0)
    assert METRIC_COLS[-2:] == ["recall_at_fpr", "partial_auc"]


def test_select_cutoff_at_max_fpr_respects_budget() -> None:
    from src.filtering.single_feature_ablation import select_cutoff_at_max_fpr

    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.7, 0.6, 0.8, 0.9, 0.95]

    choice = select_cutoff_at_max_fpr(scores, labels, max_fpr=0.0)

    # Three positives outrank every negative, but the fourth positive (0.6)
    # sits below the negative at 0.7, so a zero-FPR budget caps recall at 3/4.
    assert choice.fpr == pytest.approx(0.0)
    assert choice.threshold == pytest.approx(0.8)
    assert choice.tpr == pytest.approx(0.75)


def test_select_cutoff_at_min_tpr_minimizes_fpr() -> None:
    from src.filtering.single_feature_ablation import select_cutoff_at_min_tpr

    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.7, 0.6, 0.8, 0.9, 0.95]

    choice = select_cutoff_at_min_tpr(scores, labels, min_tpr=1.0)

    assert choice.tpr == pytest.approx(1.0)
    assert choice.threshold == pytest.approx(0.6)
    assert choice.fpr == pytest.approx(0.25)


def test_select_cutoff_at_max_fpr_never_returns_infinite_threshold() -> None:
    from src.filtering.single_feature_ablation import select_cutoff_at_max_fpr

    labels = [0, 0, 1, 1]
    scores = [0.9, 0.8, 0.2, 0.1]

    choice = select_cutoff_at_max_fpr(scores, labels, max_fpr=0.0)

    assert np.isfinite(choice.threshold)


def test_ablation_reports_six_arms_in_order(tmp_path: Path) -> None:
    from src.filtering.single_feature_ablation import run_single_feature_ablation

    paths = []
    for run in range(1, 4):
        path = tmp_path / f"features_{run}.csv"
        _write_feature_file(path, seed=run)
        paths.append(path)

    result = run_single_feature_ablation(paths)

    assert list(result.summary_df["arm"]) == [
        "faithfulness_only",
        "answer_relevancy_only",
        "context_relevancy_only",
        "ragas_3feature_classifier",
        "ragas_3feature_classifier@fpr_matched",
        "ragas_3feature_classifier@recall_matched",
    ]
    assert len(result.per_run_df) == 18


def test_matched_arm_does_not_exceed_reference_fpr_on_train(tmp_path: Path) -> None:
    from src.filtering.single_feature_ablation import run_single_feature_ablation

    path = tmp_path / "features_1.csv"
    _write_feature_file(path)

    result = run_single_feature_ablation([path])
    records = {r["arm"]: r for r in result.thresholds}

    reference = records["faithfulness_only"]
    matched = records["ragas_3feature_classifier@fpr_matched"]

    assert matched["basis"] == "fpr_matched"
    assert reference["basis"] == "youden"
    assert matched["fpr"] <= reference["fpr"] + 1e-12


def test_threshold_records_are_keyed_by_arm(tmp_path: Path) -> None:
    from src.filtering.single_feature_ablation import run_single_feature_ablation

    path = tmp_path / "features_1.csv"
    _write_feature_file(path)

    result = run_single_feature_ablation([path])

    assert len(result.thresholds) == 6
    for record in result.thresholds:
        assert "arm" in record
        assert "feature" not in record
        assert record["basis"] in {"youden", "fixed", "fpr_matched", "recall_matched"}
