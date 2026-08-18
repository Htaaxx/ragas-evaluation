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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from ..helper import _ensure_path, _safe_json_dump, get_default_models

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

    if len(labels_arr) == 0:
        raise ValueError("Cannot select threshold on an empty label array.")

    if labels_arr.min() == labels_arr.max():
        raise ValueError(
            "Threshold selection needs both classes present; "
            f"got only label {int(labels_arr[0])}."
        )

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        labels_arr, scores_arr
    )
    youden_j = true_positive_rate - false_positive_rate
    # sklearn >= 1.3 prepends an inf sentinel with TPR=FPR=0; exclude it
    youden_j_masked = np.where(np.isfinite(thresholds), youden_j, -np.inf)
    best = int(np.argmax(youden_j_masked))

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


def evaluate_multi_feature_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    run: int,
    model_name: str = "gradient_boosting",
    threshold: float = 0.5,
    random_state: int = 42,
) -> ArmResult:
    """Fit the shared sklearn pipeline on all features and score it on test.

    The pipeline definition comes from ``get_default_models`` so this arm is
    identical to the one trained in notebook 3.2, including its median
    imputer.
    """
    models = get_default_models(random_state=random_state)
    if model_name not in models:
        raise ValueError(
            f"Unknown model `{model_name}`. Available: {sorted(models)}"
        )

    model = clone(models[model_name])
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    y_pred = (probabilities >= threshold).astype(int)

    return ArmResult(
        run=run,
        arm=CLASSIFIER_ARM,
        threshold=float(threshold),
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        **_point_metrics(y_test, y_pred),
    )


def summarize_arms(per_run_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-run metrics into mean/std per arm, preserving arm order."""
    arm_order = list(dict.fromkeys(per_run_df["arm"]))
    grouped = per_run_df.groupby("arm")[METRIC_COLS].agg(["mean", "std"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]

    summary = grouped.reindex(arm_order).reset_index()
    run_counts = per_run_df.groupby("arm").size().reindex(arm_order)
    summary.insert(1, "n_runs", run_counts.to_numpy())
    return summary


@dataclass
class AblationResult:
    """Per-run metrics, aggregated summary, and the thresholds behind them."""

    per_run_df: pd.DataFrame
    summary_df: pd.DataFrame
    thresholds: List[Dict[str, Any]]


def run_single_feature_ablation(
    feature_paths: Sequence[Union[str, Path]],
    feature_cols: Optional[Sequence[str]] = None,
    label_col: str = "label",
    test_size: float = 0.2,
    seed: int = 42,
    model_name: str = "gradient_boosting",
    classifier_threshold: float = 0.5,
) -> AblationResult:
    """Compare each single RAGAS feature against the multi-feature classifier.

    One run per feature file. Every arm within a run is evaluated on the same
    test split, so differences cannot come from the data partition.
    """
    cols = list(feature_cols or DEFAULT_FEATURE_COLS)
    arm_results: List[ArmResult] = []
    thresholds: List[Dict[str, Any]] = []

    for index, path in enumerate(feature_paths):
        run = index + 1
        feature_path = _ensure_path(path)
        df = pd.read_csv(feature_path)

        missing = [c for c in cols + [label_col] if c not in df.columns]
        if missing:
            raise ValueError(f"{feature_path} is missing columns: {missing}")

        X_train, X_test, y_train, y_test = train_test_split(
            df[cols],
            df[label_col].astype(int),
            test_size=test_size,
            random_state=seed,
        )

        for col in cols:
            result, choice = evaluate_single_feature(
                feature=col,
                train_scores=X_train[col],
                y_train=y_train,
                test_scores=X_test[col],
                y_test=y_test,
                run=run,
            )
            arm_results.append(result)
            thresholds.append({"run": run, "feature": col, **asdict(choice)})

        arm_results.append(
            evaluate_multi_feature_classifier(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                run=run,
                model_name=model_name,
                threshold=classifier_threshold,
                random_state=seed,
            )
        )

        logger.info(
            "Run %d complete: train=%d, test=%d, arms=%d",
            run,
            len(X_train),
            len(X_test),
            len(cols) + 1,
        )

    per_run_df = pd.DataFrame([asdict(r) for r in arm_results])
    return AblationResult(
        per_run_df=per_run_df,
        summary_df=summarize_arms(per_run_df),
        thresholds=thresholds,
    )


def resolve_feature_paths(
    features_dir: Union[str, Path],
    n_runs: int,
    filename_template: str = "merged_ragas_features_{run}.csv",
) -> List[Path]:
    """Build the per-run feature file paths, failing loudly on a missing run."""
    if n_runs < 1:
        raise ValueError(f"n_runs must be at least 1, got {n_runs}.")
    directory = _ensure_path(features_dir)
    paths: List[Path] = []

    for run in range(1, n_runs + 1):
        path = directory / filename_template.format(run=run)
        if not path.exists():
            raise FileNotFoundError(f"Feature file not found: {path}")
        paths.append(path)

    return paths


def save_ablation_results(
    result: AblationResult,
    output_dir: Union[str, Path],
) -> Dict[str, Path]:
    """Write per-run metrics, the aggregated summary, and chosen thresholds."""
    directory = _ensure_path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    paths = {
        "per_run": directory / "single_feature_per_run.csv",
        "summary": directory / "single_feature_summary.csv",
        "thresholds": directory / "single_feature_thresholds.json",
    }

    result.per_run_df.to_csv(paths["per_run"], index=False, encoding="utf-8-sig")
    result.summary_df.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    _safe_json_dump(result.thresholds, paths["thresholds"])

    logger.info("Saved ablation results to %s", directory)
    return paths
