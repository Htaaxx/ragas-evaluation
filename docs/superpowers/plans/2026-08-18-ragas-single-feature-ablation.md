# RAGAS Single-Feature Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a report table showing that each individual RAGAS feature, even at its optimal ROC threshold, classifies answers worse than the three-feature classifier on the identical test split.

**Architecture:** A pure-Python module in `src/filtering/` loads the existing RAGAS feature CSVs, splits each with the notebook 3.2 protocol, picks a Youden's J threshold per feature on train, scores it on test, and compares against a freshly fitted `gradient_boosting` pipeline. A thin script reads parameters from YAML and writes three result files.

**Tech Stack:** Python 3, pandas, numpy, scikit-learn, PyYAML, pytest.

**Spec:** `docs/superpowers/specs/2026-08-18-ragas-single-feature-ablation-design.md`

## Global Constraints

- Never call RAGAS. Read only the existing `results/ragas_filter/merged/merged_ragas_features_{1,2,3}.csv` files.
- Split protocol is fixed: `train_test_split(X, y, test_size=0.2, random_state=42)`, no stratify.
- Feature columns are exactly `faithfulness`, `answer_relevancy`, `context_relevancy`.
- Label convention: `1` = accepted / faithful, `0` = rejected / hallucinated.
- Never sign-flip a feature, even when its ROC-AUC is below 0.5.
- Thresholds are selected on train only; test data must not influence them.
- Missing feature values are imputed with the **train** median.
- PEP8, max 100 characters per line, type hints everywhere, `@dataclass` for containers.
- Use the `logging` module, never `print`.
- No hardcoded paths or thresholds in the script — read them from `configs/experiments/filter_training.yaml`.
- **Commits require explicit user approval.** Commit steps below are prepared but must not run until the user asks.

---

### Task 1: Threshold selection and point metrics

**Files:**
- Create: `src/filtering/single_feature_ablation.py`
- Test: `tests/test_single_feature_ablation.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `DEFAULT_FEATURE_COLS: list[str]` = `["faithfulness", "answer_relevancy", "context_relevancy"]`
  - `CLASSIFIER_ARM: str` = `"ragas_3feature_classifier"`
  - `METRIC_COLS: list[str]` = `["threshold", "roc_auc", "accuracy", "precision", "recall", "f1", "fpr"]`
  - `ThresholdChoice` dataclass with float fields `threshold`, `tpr`, `fpr`, `youden_j`
  - `select_threshold_youden(scores: Sequence[float], labels: Sequence[int]) -> ThresholdChoice`
  - `_point_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]` returning keys `accuracy`, `precision`, `recall`, `f1`, `fpr`

- [ ] **Step 1: Set up the Python environment**

The development machine has no interpreter with scikit-learn. Create one:

```bash
cd /Users/dev2/ragas-evaluation
/opt/homebrew/bin/python3.12 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install "pandas>=1.5" "numpy>=1.24" "scikit-learn>=1.3" "pyyaml>=6.0" pytest
```

Expected: `Successfully installed ... scikit-learn-1.x ...`. Do not install the full `requirements.txt`; `torch`, `transformers`, and `ragas` are unused here.

Verify:

```bash
./venv/bin/python -c "import sklearn, pandas, yaml; print(sklearn.__version__)"
```

Expected: a version string such as `1.5.2`.

- [ ] **Step 2: Write the failing tests**

Create `tests/test_single_feature_ablation.py`:

```python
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
```

- [ ] **Step 3: Run the tests to verify they fail**

```bash
./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v
```

Expected: FAIL at collection with `ModuleNotFoundError: No module named 'src.filtering.single_feature_ablation'`.

- [ ] **Step 4: Write the module with the threshold logic**

Create `src/filtering/single_feature_ablation.py`:

```python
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
```

- [ ] **Step 5: Run the tests to verify they pass**

```bash
./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v
```

Expected: 2 passed.

- [ ] **Step 6: Stage the commit (run only with user approval)**

```bash
git add src/filtering/single_feature_ablation.py tests/test_single_feature_ablation.py
git commit -m "feat: add Youden threshold selection for RAGAS feature ablation"
```

---

### Task 2: Single-feature arm evaluation

**Files:**
- Modify: `src/filtering/single_feature_ablation.py` (append after `_point_metrics`)
- Test: `tests/test_single_feature_ablation.py`

**Interfaces:**
- Consumes: `ThresholdChoice`, `select_threshold_youden`, `_point_metrics` from Task 1.
- Produces:
  - `ArmResult` dataclass with fields `run: int`, `arm: str`, `threshold: float`, `roc_auc: float`, `accuracy: float`, `precision: float`, `recall: float`, `f1: float`, `fpr: float`
  - `evaluate_single_feature(feature: str, train_scores: pd.Series, y_train: pd.Series, test_scores: pd.Series, y_test: pd.Series, run: int) -> Tuple[ArmResult, ThresholdChoice]`, producing `arm` named `f"{feature}_only"`

- [ ] **Step 1: Write the failing test**

First add the two third-party imports these tests need to the test file's import block, above `import pytest`:

```python
import numpy as np
import pandas as pd
```

Then append to `tests/test_single_feature_ablation.py`:

```python
def test_evaluate_single_feature_uses_train_threshold_on_test() -> None:
    from src.filtering.single_feature_ablation import evaluate_single_feature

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
    from src.filtering.single_feature_ablation import evaluate_single_feature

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
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v
```

Expected: FAIL with `ImportError: cannot import name 'evaluate_single_feature'`.

- [ ] **Step 3: Write the implementation**

First extend the module's import block with exactly what this task needs, keeping the existing groups and alphabetical order — `Tuple` joins the `typing` import, `pandas` joins the third-party group, and `roc_auc_score` joins the `sklearn.metrics` group:

```python
from typing import Dict, Sequence, Tuple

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
```

Then append to `src/filtering/single_feature_ablation.py`:

```python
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
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Stage the commit (run only with user approval)**

```bash
git add src/filtering/single_feature_ablation.py tests/test_single_feature_ablation.py
git commit -m "feat: evaluate single RAGAS features at their optimal threshold"
```

---

### Task 3: Classifier arm, run loop, and summary table

**Files:**
- Modify: `src/filtering/single_feature_ablation.py` (append after `evaluate_single_feature`)
- Test: `tests/test_single_feature_ablation.py`

**Interfaces:**
- Consumes: `ArmResult`, `evaluate_single_feature`, `CLASSIFIER_ARM`, `METRIC_COLS`, `DEFAULT_FEATURE_COLS` from Tasks 1-2.
- Produces:
  - `evaluate_multi_feature_classifier(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, run: int, model_name: str = "gradient_boosting", threshold: float = 0.5, random_state: int = 42) -> ArmResult`
  - `summarize_arms(per_run_df: pd.DataFrame) -> pd.DataFrame` with columns `arm`, `n_runs`, and `{metric}_mean` / `{metric}_std` for every entry in `METRIC_COLS`
  - `AblationResult` dataclass with fields `per_run_df: pd.DataFrame`, `summary_df: pd.DataFrame`, `thresholds: List[Dict[str, Any]]`
  - `run_single_feature_ablation(feature_paths: Sequence[Union[str, Path]], feature_cols: Optional[Sequence[str]] = None, label_col: str = "label", test_size: float = 0.2, seed: int = 42, model_name: str = "gradient_boosting", classifier_threshold: float = 0.5) -> AblationResult`

- [ ] **Step 1: Write the failing tests**

First add the standard-library import these tests need to the test file's import block, above the third-party group:

```python
from pathlib import Path
```

Then append to `tests/test_single_feature_ablation.py`:

```python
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
        r for r in result.thresholds if r["feature"] == "faithfulness"
    )
    assert record["run"] == 1
    assert record["threshold"] == pytest.approx(expected.threshold)


def test_ablation_summary_contains_all_four_arms(tmp_path: Path) -> None:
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
    ]
    assert len(result.per_run_df) == 12
    assert (result.summary_df["n_runs"] == 3).all()
    for metric in ["threshold", "roc_auc", "accuracy", "f1", "fpr"]:
        assert f"{metric}_mean" in result.summary_df.columns
        assert f"{metric}_std" in result.summary_df.columns


def test_ablation_classifier_beats_weakest_feature(tmp_path: Path) -> None:
    from src.filtering.single_feature_ablation import run_single_feature_ablation

    path = tmp_path / "features_1.csv"
    _write_feature_file(path)

    result = run_single_feature_ablation([path])
    by_arm = result.per_run_df.set_index("arm")["f1"]

    assert by_arm["ragas_3feature_classifier"] > by_arm["context_relevancy_only"]


def test_ablation_rejects_missing_columns(tmp_path: Path) -> None:
    from src.filtering.single_feature_ablation import run_single_feature_ablation

    path = tmp_path / "features_1.csv"
    _write_feature_file(path)
    pd.read_csv(path).drop(columns=["answer_relevancy"]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="answer_relevancy"):
        run_single_feature_ablation([path])
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v
```

Expected: FAIL with `ImportError: cannot import name 'run_single_feature_ablation'`.

- [ ] **Step 3: Write the implementation**

First extend the module's import block with exactly what this task needs, keeping the existing groups and alphabetical order:

```python
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from sklearn.base import clone
from sklearn.model_selection import train_test_split

from ..helper import _ensure_path, get_default_models
```

Then append to `src/filtering/single_feature_ablation.py`:

```python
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
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v
```

Expected: 8 passed.

- [ ] **Step 5: Stage the commit (run only with user approval)**

```bash
git add src/filtering/single_feature_ablation.py tests/test_single_feature_ablation.py
git commit -m "feat: compare single-feature thresholds against the 3-feature classifier"
```

---

### Task 4: Persistence, config, and script entry point

**Files:**
- Modify: `src/filtering/single_feature_ablation.py` (append after `run_single_feature_ablation`)
- Modify: `configs/experiments/filter_training.yaml` (append a new top-level section)
- Create: `scripts/run_single_feature_ablation.py`
- Test: `tests/test_single_feature_ablation.py`

**Interfaces:**
- Consumes: `AblationResult`, `run_single_feature_ablation` from Task 3.
- Produces:
  - `resolve_feature_paths(features_dir: Union[str, Path], n_runs: int, filename_template: str = "merged_ragas_features_{run}.csv") -> List[Path]`
  - `save_ablation_results(result: AblationResult, output_dir: Union[str, Path]) -> Dict[str, Path]` returning keys `per_run`, `summary`, `thresholds`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_single_feature_ablation.py`:

```python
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
    assert len(pd.read_csv(written["per_run"])) == 12
    assert len(pd.read_csv(written["summary"])) == 4
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v
```

Expected: FAIL with `ImportError: cannot import name 'resolve_feature_paths'`.

- [ ] **Step 3: Write the persistence helpers**

First extend the existing `..helper` import to add the JSON writer, keeping alphabetical order:

```python
from ..helper import _ensure_path, _safe_json_dump, get_default_models
```

Then append to `src/filtering/single_feature_ablation.py`:

```python
def resolve_feature_paths(
    features_dir: Union[str, Path],
    n_runs: int,
    filename_template: str = "merged_ragas_features_{run}.csv",
) -> List[Path]:
    """Build the per-run feature file paths, failing loudly on a missing run."""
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
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v
```

Expected: 10 passed.

- [ ] **Step 5: Add the config section**

Append to `configs/experiments/filter_training.yaml`:

```yaml
# Single-feature vs three-feature RAGAS ablation (no RAGAS calls; reads 3.1 output)
single_feature_ablation:
  features_dir: results/ragas_filter/merged
  filename_template: merged_ragas_features_{run}.csv
  feature_cols:
    - faithfulness
    - answer_relevancy
    - context_relevancy
  label_col: label
  n_runs: 3
  test_size: 0.2
  seed: 42
  model: gradient_boosting
  classifier_threshold: 0.5
  output_dir: results/ragas_filter/ablation
```

- [ ] **Step 6: Write the script entry point**

Create `scripts/run_single_feature_ablation.py`:

```python
#!/usr/bin/env python
"""Compare single RAGAS features against the three-feature filter.

Reads the feature tables produced by notebook 3.1 and never calls RAGAS.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.filtering.config_loader import load_config_section, resolve_path
from src.filtering.single_feature_ablation import (
    resolve_feature_paths,
    run_single_feature_ablation,
    save_ablation_results,
)

DEFAULT_CONFIG = "configs/experiments/filter_training.yaml"
CONFIG_SECTION = "single_feature_ablation"

logger = logging.getLogger(__name__)


def _override(cli_value: Any, config_value: Any) -> Any:
    """Prefer an explicit CLI value, including falsy ones like 0 or 0.0."""
    return config_value if cli_value is None else cli_value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--features-dir", default=None)
    parser.add_argument("--n-runs", type=int, default=None)
    parser.add_argument("--test-size", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = parse_args()
    cfg = load_config_section(args.config, CONFIG_SECTION)
    if not cfg:
        raise ValueError(
            f"Section `{CONFIG_SECTION}` not found in {args.config}"
        )

    features_dir = _override(args.features_dir, cfg["features_dir"])
    n_runs = int(_override(args.n_runs, cfg["n_runs"]))
    test_size = float(_override(args.test_size, cfg["test_size"]))
    seed = int(_override(args.seed, cfg["seed"]))
    model_name = _override(args.model, cfg["model"])
    output_dir = _override(args.output_dir, cfg["output_dir"])

    feature_paths = resolve_feature_paths(
        resolve_path(features_dir),
        n_runs=n_runs,
        filename_template=cfg["filename_template"],
    )
    logger.info("Using %d feature file(s) from %s", len(feature_paths), features_dir)

    result = run_single_feature_ablation(
        feature_paths=feature_paths,
        feature_cols=cfg["feature_cols"],
        label_col=cfg["label_col"],
        test_size=test_size,
        seed=seed,
        model_name=model_name,
        classifier_threshold=float(cfg["classifier_threshold"]),
    )
    save_ablation_results(result, resolve_path(output_dir))

    logger.info(
        "Ablation summary:\n%s",
        result.summary_df.to_string(index=False),
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Run the full test suite**

```bash
./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v
```

Expected: 10 passed. The other test modules import `torch`, which this lean environment lacks, so scope the run to this file.

- [ ] **Step 8: Stage the commit (run only with user approval)**

```bash
git add src/filtering/single_feature_ablation.py tests/test_single_feature_ablation.py \
    scripts/run_single_feature_ablation.py configs/experiments/filter_training.yaml
git commit -m "feat: add script and config for the RAGAS single-feature ablation"
```

---

### Task 5: Export the module and run the real experiment

**Files:**
- Modify: `src/filtering/__init__.py:23-57`
- Modify: `README.md`
- Creates at runtime: `results/ragas_filter/ablation/single_feature_per_run.csv`, `single_feature_summary.csv`, `single_feature_thresholds.json`

**Interfaces:**
- Consumes: `run_single_feature_ablation`, `save_ablation_results`, `resolve_feature_paths` from Tasks 3-4.
- Produces: the three result files and the public exports `run_single_feature_ablation`, `save_ablation_results`, `select_threshold_youden`.

- [ ] **Step 1: Add the lazy exports**

In `src/filtering/__init__.py`, add these three entries to the `__all__` list, keeping it alphabetical:

```python
    "run_single_feature_ablation",
    "save_ablation_results",
    "select_threshold_youden",
```

Then add these entries to the `_LAZY_ATTRS` dict:

```python
    "run_single_feature_ablation": (
        ".single_feature_ablation",
        "run_single_feature_ablation",
    ),
    "save_ablation_results": (
        ".single_feature_ablation",
        "save_ablation_results",
    ),
    "select_threshold_youden": (
        ".single_feature_ablation",
        "select_threshold_youden",
    ),
```

Lazy registration matters: the module imports `src.helper`, which pulls in optional XGBoost, and the package docstring promises that light helpers stay importable without heavy dependencies.

- [ ] **Step 2: Verify the exports resolve**

```bash
./venv/bin/python -c "
from src.filtering import select_threshold_youden, run_single_feature_ablation
print(select_threshold_youden([0.1, 0.9], [0, 1]))
"
```

Expected: `ThresholdChoice(threshold=0.9, tpr=1.0, fpr=0.0, youden_j=1.0)`.

- [ ] **Step 3: Run the real ablation**

```bash
./venv/bin/python scripts/run_single_feature_ablation.py
```

Expected: INFO lines for three runs (`train=7844, test=1962`), then a four-row summary table. Runtime under 10 seconds.

- [ ] **Step 4: Sanity-check the numbers against notebook 3.2**

```bash
./venv/bin/python -c "
import pandas as pd
summary = pd.read_csv('results/ragas_filter/ablation/single_feature_summary.csv')
print(summary[['arm', 'roc_auc_mean', 'f1_mean', 'fpr_mean']].to_string(index=False))
"
```

Expected: the `ragas_3feature_classifier` row shows `f1_mean` near 0.890 and `roc_auc_mean` near 0.954, matching `results/ragas_filter/merged/average_results.csv`. A large deviation means the split or model wiring drifted from the 3.2 protocol — stop and investigate rather than reporting the table.

- [ ] **Step 5: Document the experiment in the README**

In `README.md`, directly after the "### 3.2 Filter training" subsection (which ends with the `ragas_filter.py` entry-points line), insert the markdown below. It contains its own fenced blocks, so the outer fence here uses four backticks — write only the inner content into the README.

````markdown
### 3.3 Single-feature ablation

Answers the question "why three RAGAS signals instead of one?". Each feature is
given its optimal ROC threshold (Youden's J, fitted on train) and compared with
the three-feature classifier on the same test split. Reads the 3.1 feature
files; makes no API calls.

```bash
python scripts/run_single_feature_ablation.py
```

**Outputs:**

```text
results/ragas_filter/ablation/single_feature_per_run.csv
results/ragas_filter/ablation/single_feature_summary.csv
results/ragas_filter/ablation/single_feature_thresholds.json
```

Library entry point: `src/filtering/single_feature_ablation.py`.
````

- [ ] **Step 6: Stage the commit (run only with user approval)**

```bash
git add src/filtering/__init__.py README.md results/ragas_filter/ablation
git commit -m "feat: report single-feature RAGAS ablation results"
```

---

## Verification

After Task 5, all of the following must hold:

- `./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v` reports 10 passed.
- `results/ragas_filter/ablation/single_feature_summary.csv` has 4 rows, one per arm.
- The classifier row's `f1_mean` is within 0.01 of the 0.890 recorded in `average_results.csv`.
- `single_feature_thresholds.json` contains 9 records (3 runs x 3 features), each with `threshold`, `tpr`, `fpr`, `youden_j`.
- No file under `results/ragas_filter/merged/` was modified.
