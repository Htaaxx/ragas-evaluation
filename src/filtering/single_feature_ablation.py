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
CLASSIFIER_FPR_MATCHED_ARM = "ragas_3feature_classifier@fpr_matched"
CLASSIFIER_RECALL_MATCHED_ARM = "ragas_3feature_classifier@recall_matched"
METRIC_COLS = [
    "threshold",
    "roc_auc",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fpr",
    "recall_at_fpr",
    "partial_auc",
]


@dataclass
class ThresholdChoice:
    """Operating point chosen on the ROC curve of a single score."""

    threshold: float
    tpr: float
    fpr: float
    youden_j: float


def _finite_roc(
    scores: Sequence[float],
    labels: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ROC points with the infinite sentinel row dropped.

    ``roc_curve`` prepends a threshold of ``inf`` (TPR and FPR both zero) that
    no score can ever reach; selecting it would produce an arm that rejects
    everything while reporting a false-positive rate of zero.
    """
    labels_arr = np.asarray(labels, dtype=int)
    if labels_arr.size == 0:
        raise ValueError("Cannot select threshold on an empty label array.")
    if labels_arr.min() == labels_arr.max():
        raise ValueError(
            "Threshold selection needs both classes present; "
            f"got only label {int(labels_arr[0])}."
        )

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        labels_arr, np.asarray(scores, dtype=float)
    )
    finite = np.isfinite(thresholds)
    return (
        false_positive_rate[finite],
        true_positive_rate[finite],
        thresholds[finite],
    )


def select_threshold_youden(
    scores: Sequence[float],
    labels: Sequence[int],
) -> ThresholdChoice:
    """Pick the ROC operating point that maximizes Youden's J (TPR - FPR).

    Scores are never sign-flipped: a feature that separates worse than chance
    is reported as such rather than silently inverted.
    """
    false_positive_rate, true_positive_rate, thresholds = _finite_roc(scores, labels)
    youden_j = true_positive_rate - false_positive_rate
    best = int(np.argmax(youden_j))

    return ThresholdChoice(
        threshold=float(thresholds[best]),
        tpr=float(true_positive_rate[best]),
        fpr=float(false_positive_rate[best]),
        youden_j=float(youden_j[best]),
    )


def select_cutoff_at_max_fpr(
    scores: Sequence[float],
    labels: Sequence[int],
    max_fpr: float,
) -> ThresholdChoice:
    """Highest-recall cutoff whose false-positive rate stays within a budget.

    Used to score the classifier at a rival arm's false-positive rate, so the
    two can be compared at one shared operating point instead of at whichever
    point each happened to land on.
    """
    false_positive_rate, true_positive_rate, thresholds = _finite_roc(scores, labels)

    within_budget = np.flatnonzero(false_positive_rate <= max_fpr)
    if within_budget.size == 0:
        # No cutoff is that strict; fall back to the strictest one available.
        best = int(np.argmin(false_positive_rate))
    else:
        best = int(within_budget[np.argmax(true_positive_rate[within_budget])])

    return ThresholdChoice(
        threshold=float(thresholds[best]),
        tpr=float(true_positive_rate[best]),
        fpr=float(false_positive_rate[best]),
        youden_j=float(true_positive_rate[best] - false_positive_rate[best]),
    )


def select_cutoff_at_min_tpr(
    scores: Sequence[float],
    labels: Sequence[int],
    min_tpr: float,
) -> ThresholdChoice:
    """Lowest-false-positive cutoff that still reaches a required recall."""
    false_positive_rate, true_positive_rate, thresholds = _finite_roc(scores, labels)

    reaching_recall = np.flatnonzero(true_positive_rate >= min_tpr)
    if reaching_recall.size == 0:
        # That recall is unreachable; fall back to the highest recall available.
        best = int(np.argmax(true_positive_rate))
    else:
        best = int(reaching_recall[np.argmin(false_positive_rate[reaching_recall])])

    return ThresholdChoice(
        threshold=float(thresholds[best]),
        tpr=float(true_positive_rate[best]),
        fpr=float(false_positive_rate[best]),
        youden_j=float(true_positive_rate[best] - false_positive_rate[best]),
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


def _curve_diagnostics(
    y_true: Sequence[int],
    scores: Sequence[float],
    recall_at_fpr: float = 0.01,
    partial_auc_max_fpr: float = 0.05,
) -> Dict[str, float]:
    """Describe an arm's behaviour in the low-false-positive regime.

    ``recall_at_fpr`` is the highest recall reachable without exceeding the
    given false-positive budget — the question a deployed filter actually
    asks. ``partial_auc`` is scikit-learn's McClish-standardized partial AUC
    over ``[0, partial_auc_max_fpr]``; standardization maps chance to 0.5 and
    compresses everything worse than chance into a thin band just beneath it
    (about 0.487 at ``max_fpr=0.05``), so it cannot express how far below
    chance an arm sits. The full-range ``roc_auc`` column remains the honest
    headline for that.
    """
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, scores)
    within_budget = true_positive_rate[false_positive_rate <= recall_at_fpr]

    return {
        "recall_at_fpr": float(within_budget.max()) if within_budget.size else 0.0,
        "partial_auc": float(
            roc_auc_score(y_true, scores, max_fpr=partial_auc_max_fpr)
        ),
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
    recall_at_fpr: float
    partial_auc: float


def _arm_result(
    run: int,
    arm: str,
    threshold: float,
    y_test: pd.Series,
    test_scores: pd.Series,
    recall_at_fpr: float = 0.01,
    partial_auc_max_fpr: float = 0.05,
) -> ArmResult:
    """Assemble one arm's test metrics from its scores and its cutoff.

    Every arm — single feature or classifier — goes through here, so all arms
    are scored by identical code and the diagnostics can never be computed one
    way for one arm and another way for its rival.
    """
    y_pred = (test_scores >= threshold).astype(int)

    return ArmResult(
        run=run,
        arm=arm,
        threshold=float(threshold),
        roc_auc=float(roc_auc_score(y_test, test_scores)),
        **_point_metrics(y_test, y_pred),
        **_curve_diagnostics(
            y_test,
            test_scores,
            recall_at_fpr=recall_at_fpr,
            partial_auc_max_fpr=partial_auc_max_fpr,
        ),
    )


def evaluate_single_feature(
    feature: str,
    train_scores: pd.Series,
    y_train: pd.Series,
    test_scores: pd.Series,
    y_test: pd.Series,
    run: int,
    recall_at_fpr: float = 0.01,
    partial_auc_max_fpr: float = 0.05,
) -> Tuple[ArmResult, ThresholdChoice]:
    """Threshold one feature on train, then score that threshold on test."""
    train_median = float(train_scores.median())
    train_filled = train_scores.fillna(train_median)
    test_filled = test_scores.fillna(train_median)

    choice = select_threshold_youden(train_filled, y_train)
    result = _arm_result(
        run=run,
        arm=f"{feature}_only",
        threshold=choice.threshold,
        y_test=y_test,
        test_scores=test_filled,
        recall_at_fpr=recall_at_fpr,
        partial_auc_max_fpr=partial_auc_max_fpr,
    )
    return result, choice


def fit_classifier_probabilities(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    model_name: str = "gradient_boosting",
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series]:
    """Fit the shared pipeline once and return positive-class scores.

    The pipeline definition comes from ``get_default_models`` so this arm is
    identical to the one trained in notebook 3.2, including its median
    imputer. Train scores are returned too because the matched cutoffs must be
    selected on train.
    """
    models = get_default_models(random_state=random_state)
    if model_name not in models:
        raise ValueError(
            f"Unknown model `{model_name}`. Available: {sorted(models)}"
        )

    model = clone(models[model_name])
    model.fit(X_train, y_train)

    return (
        pd.Series(model.predict_proba(X_train)[:, 1], index=X_train.index),
        pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index),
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
    match_reference_feature: str = "faithfulness",
    recall_at_fpr: float = 0.01,
    partial_auc_max_fpr: float = 0.05,
) -> AblationResult:
    """Compare each single RAGAS feature against the multi-feature classifier.

    One run per feature file. Every arm within a run is evaluated on the same
    test split, so differences cannot come from the data partition.

    The classifier is reported three times: at the default cutoff, at the
    cutoff matching the reference feature's train false-positive rate
    (``@fpr_matched``), and at the cutoff matching its train recall
    (``@recall_matched``). This answers: what does the classifier do at the
    reference feature's own operating point?

    ``recall_at_fpr`` and ``partial_auc_max_fpr`` define the low-FPR reporting
    band for all arms.
    """
    cols = list(feature_cols or DEFAULT_FEATURE_COLS)
    if match_reference_feature not in cols:
        raise ValueError(
            f"match_reference_feature `{match_reference_feature}` is not "
            f"among the feature columns {cols}."
        )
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

        feature_choices: Dict[str, ThresholdChoice] = {}
        for col in cols:
            result, choice = evaluate_single_feature(
                feature=col,
                train_scores=X_train[col],
                y_train=y_train,
                test_scores=X_test[col],
                y_test=y_test,
                run=run,
                recall_at_fpr=recall_at_fpr,
                partial_auc_max_fpr=partial_auc_max_fpr,
            )
            arm_results.append(result)
            feature_choices[col] = choice
            thresholds.append(
                {
                    "run": run,
                    "arm": f"{col}_only",
                    "basis": "youden",
                    **asdict(choice),
                }
            )

        train_probabilities, test_probabilities = fit_classifier_probabilities(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            model_name=model_name,
            random_state=seed,
        )
        reference = feature_choices[match_reference_feature]
        matched_cutoffs = {
            CLASSIFIER_ARM: (
                ThresholdChoice(
                    threshold=float(classifier_threshold),
                    tpr=float("nan"),
                    fpr=float("nan"),
                    youden_j=float("nan"),
                ),
                "fixed",
            ),
            CLASSIFIER_FPR_MATCHED_ARM: (
                select_cutoff_at_max_fpr(
                    train_probabilities, y_train, max_fpr=reference.fpr
                ),
                "fpr_matched",
            ),
            CLASSIFIER_RECALL_MATCHED_ARM: (
                select_cutoff_at_min_tpr(
                    train_probabilities, y_train, min_tpr=reference.tpr
                ),
                "recall_matched",
            ),
        }

        for arm, (choice, basis) in matched_cutoffs.items():
            arm_results.append(
                _arm_result(
                    run=run,
                    arm=arm,
                    threshold=choice.threshold,
                    y_test=y_test,
                    test_scores=test_probabilities,
                    recall_at_fpr=recall_at_fpr,
                    partial_auc_max_fpr=partial_auc_max_fpr,
                )
            )
            # _safe_json_dump writes NaN, which Python reads back but strict
            # JSON parsers reject; that is acceptable for this diagnostic file.
            thresholds.append(
                {"run": run, "arm": arm, "basis": basis, **asdict(choice)}
            )

        logger.info(
            "Run %d complete: train=%d, test=%d, arms=%d",
            run,
            len(X_train),
            len(X_test),
            len(cols) + 3,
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
