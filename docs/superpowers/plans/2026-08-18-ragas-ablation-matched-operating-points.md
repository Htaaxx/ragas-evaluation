# RAGAS Ablation: Matched Operating Points Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the single-feature ablation table a fair comparison by scoring the three-feature classifier at the same operating point as the strongest single feature, and by adding two metrics that describe the low-false-positive regime the thesis actually deploys in.

**Architecture:** Extends `src/filtering/single_feature_ablation.py`. Every arm gains two threshold-free diagnostics computed from its test ROC curve. The classifier is fitted once per run and then scored at three cutoffs: the default 0.5, the cutoff matching the reference feature's train FPR, and the cutoff matching its train recall. All cutoffs are still selected on train only.

**Tech Stack:** Python 3, pandas, numpy, scikit-learn, PyYAML, pytest.

**Why this exists:** The first ablation (plan `2026-08-18-ragas-single-feature-ablation.md`) produced a table where `faithfulness_only` reports FPR 0.005 against the classifier's 0.062. Those two numbers sit at different points on their respective ROC curves, so the column invites the conclusion that one signal filters better than three. The comparison must be made at a shared operating point before the table can answer the reviewer's question.

## Global Constraints

- Never call RAGAS. Read only the existing `results/ragas_filter/merged/merged_ragas_features_{1,2,3}.csv` files.
- Split protocol stays fixed: `train_test_split(X, y, test_size=0.2, random_state=42)`, no stratify.
- Feature columns are exactly `faithfulness`, `answer_relevancy`, `context_relevancy`.
- Label convention: `1` = accepted / faithful, `0` = rejected / hallucinated.
- Never sign-flip a feature, even when its ROC-AUC is below 0.5.
- **Every cutoff — feature thresholds and classifier probability cutoffs alike — is selected on train only. A matched cutoff derived from test FPR or test recall would be leakage and invalidates the experiment.**
- Missing feature values are imputed with the train median.
- Every arm within a run is evaluated on the same test split.
- The classifier pipeline comes from `get_default_models`, never a locally redefined estimator.
- The classifier is fitted **once per run** and reused across its three cutoffs — refitting per cutoff would waste time and risk divergence.
- The four existing arms' published metrics must not change: `faithfulness_only` f1 0.8763 / fpr 0.00546 / threshold 1.0; `answer_relevancy_only` f1 0.6747 / roc_auc 0.4521; `context_relevancy_only` f1 0.3955 / roc_auc 0.4784; `ragas_3feature_classifier` f1 0.8899 / roc_auc 0.9539 / fpr 0.0621.
- PEP8, max 100 characters per line, type hints everywhere, `@dataclass` for containers.
- Use the `logging` module, never `print`.
- Imports are trimmed per file to what that file's code references, merged into existing statements rather than duplicated.
- No hardcoded paths or thresholds in the script — read them from `configs/experiments/filter_training.yaml`.
- Commits are approved on branch `feat/ragas-single-feature-ablation`. Never push.
- Run Python through `./venv/bin/python`. Never run the whole test suite — other modules need `torch`, which that venv lacks. Scope pytest to `tests/test_single_feature_ablation.py`.

## Starting State

`src/filtering/single_feature_ablation.py` (approximately 350 lines) contains, in order: module docstring; imports; `logger`; constants `DEFAULT_FEATURE_COLS`, `CLASSIFIER_ARM`, `METRIC_COLS`; `ThresholdChoice`; `select_threshold_youden`; `_point_metrics`; `ArmResult`; `evaluate_single_feature`; `evaluate_multi_feature_classifier`; `summarize_arms`; `AblationResult`; `run_single_feature_ablation`; `resolve_feature_paths`; `save_ablation_results`.

`tests/test_single_feature_ablation.py` has 16 passing tests and a module-level helper `_write_feature_file(path, n_rows=200, seed=0)`.

---

### Task 1: Low-FPR diagnostics on every arm

**Files:**
- Modify: `src/filtering/single_feature_ablation.py`
- Test: `tests/test_single_feature_ablation.py`

**Interfaces:**
- Consumes: `ThresholdChoice`, `select_threshold_youden`, `_point_metrics`, `ArmResult`, `METRIC_COLS` as they exist today.
- Produces:
  - `_curve_diagnostics(y_true: Sequence[int], scores: Sequence[float], recall_at_fpr: float = 0.01, partial_auc_max_fpr: float = 0.05) -> Dict[str, float]` returning keys `recall_at_fpr` and `partial_auc`
  - `ArmResult` gains two trailing float fields: `recall_at_fpr`, `partial_auc`
  - `_arm_result(run: int, arm: str, threshold: float, y_test: pd.Series, test_scores: pd.Series, recall_at_fpr: float = 0.01, partial_auc_max_fpr: float = 0.05) -> ArmResult` — the single place every arm's metrics are assembled
  - `METRIC_COLS` gains `"recall_at_fpr"` and `"partial_auc"` at the end

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_single_feature_ablation.py`:

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v`
Expected: FAIL with `ImportError: cannot import name '_curve_diagnostics'`.

- [ ] **Step 3: Extend the constants**

In `src/filtering/single_feature_ablation.py`, append the two new names to `METRIC_COLS` so it reads:

```python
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
```

- [ ] **Step 4: Add the diagnostics helper**

Insert after `_point_metrics` in `src/filtering/single_feature_ablation.py`:

```python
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
```

- [ ] **Step 5: Extend `ArmResult` and add the shared assembler**

Add the two fields to the end of the `ArmResult` dataclass so it reads:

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
    recall_at_fpr: float
    partial_auc: float
```

Then insert this assembler immediately after the dataclass:

```python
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
```

- [ ] **Step 6: Route the existing arms through the assembler**

Replace the body of `evaluate_single_feature` after the threshold selection with a call to `_arm_result`, and add the two pass-through parameters. The function becomes:

```python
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
```

Apply the same treatment to `evaluate_multi_feature_classifier`: keep its signature, add the same two trailing parameters with the same defaults, and replace its metric assembly with `_arm_result`, passing `arm=CLASSIFIER_ARM`, `threshold=threshold`, and `test_scores=pd.Series(probabilities, index=X_test.index)`. The `pd.Series` wrapper matters — `_arm_result` calls `.astype(int)` and `.fillna` semantics on a Series, and aligning the index to `X_test` keeps it positionally matched with `y_test`.

Then update `run_single_feature_ablation` to forward the two new parameters to both arms. Add them to its signature as `recall_at_fpr: float = 0.01` and `partial_auc_max_fpr: float = 0.05`, documented in the docstring as the low-FPR reporting band.

- [ ] **Step 7: Run the tests to verify they pass**

Run: `./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v -W default`
Expected: 20 passed (16 existing plus 4 new), no warnings.

- [ ] **Step 8: Confirm the published metrics did not move**

```bash
./venv/bin/python scripts/run_single_feature_ablation.py
./venv/bin/python -c "
import pandas as pd
summary = pd.read_csv('results/ragas_filter/ablation/single_feature_summary.csv')
cols = ['arm', 'roc_auc_mean', 'f1_mean', 'fpr_mean', 'recall_at_fpr_mean', 'partial_auc_mean']
print(summary[cols].to_string(index=False))
"
```

Expected: the four existing arms keep `f1_mean` 0.8763 / 0.6747 / 0.3955 / 0.8899 and `fpr_mean` 0.00546 / 0.9260 / 0.4176 / 0.0621, with two new populated columns. If any existing number moves, STOP, do not commit, and report BLOCKED with the before and after values.

- [ ] **Step 9: Commit**

```bash
git add src/filtering/single_feature_ablation.py tests/test_single_feature_ablation.py \
    results/ragas_filter/ablation
git commit -m "feat: report low-FPR recall and partial AUC for every ablation arm"
```

---

### Task 2: Matched-operating-point classifier arms

**Files:**
- Modify: `src/filtering/single_feature_ablation.py`
- Modify: `configs/experiments/filter_training.yaml`
- Modify: `README.md`
- Test: `tests/test_single_feature_ablation.py`

**Interfaces:**
- Consumes from Task 1: `_arm_result`, `_curve_diagnostics`, the extended `ArmResult` and `METRIC_COLS`, and `select_threshold_youden`, `ThresholdChoice`, `resolve_feature_paths`, `save_ablation_results` as they exist.
- Produces:
  - `CLASSIFIER_FPR_MATCHED_ARM: str` = `"ragas_3feature_classifier@fpr_matched"`
  - `CLASSIFIER_RECALL_MATCHED_ARM: str` = `"ragas_3feature_classifier@recall_matched"`
  - `select_cutoff_at_max_fpr(scores: Sequence[float], labels: Sequence[int], max_fpr: float) -> ThresholdChoice`
  - `select_cutoff_at_min_tpr(scores: Sequence[float], labels: Sequence[int], min_tpr: float) -> ThresholdChoice`
  - `fit_classifier_probabilities(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, model_name: str = "gradient_boosting", random_state: int = 42) -> Tuple[pd.Series, pd.Series]` returning train and test positive-class scores
  - `run_single_feature_ablation` gains `match_reference_feature: str = "faithfulness"`
  - Threshold records gain the keys `arm` and `basis`; the `feature` key is replaced by `arm`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_single_feature_ablation.py`:

```python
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
```

Then update the two existing tests that assume the old shape:

- `test_ablation_threshold_comes_from_train_split_only` looks up `r["feature"] == "faithfulness"`; change it to `r["arm"] == "faithfulness_only"`.
- `test_ablation_summary_contains_all_four_arms` asserts four arms and 12 per-run rows; it is superseded by `test_ablation_reports_six_arms_in_order`, so delete it rather than leaving two tests asserting contradictory arm lists.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v`
Expected: FAIL with `ImportError: cannot import name 'select_cutoff_at_max_fpr'`.

- [ ] **Step 3: Add the two arm-name constants**

Below `CLASSIFIER_ARM` in `src/filtering/single_feature_ablation.py`:

```python
CLASSIFIER_FPR_MATCHED_ARM = "ragas_3feature_classifier@fpr_matched"
CLASSIFIER_RECALL_MATCHED_ARM = "ragas_3feature_classifier@recall_matched"
```

- [ ] **Step 4: Add the matched cutoff selectors**

Insert after `select_threshold_youden`:

```python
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
        raise ValueError("Cutoff selection needs at least one labelled row.")
    if labels_arr.min() == labels_arr.max():
        raise ValueError(
            "Cutoff selection needs both classes present; "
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
```

Then simplify `select_threshold_youden` to reuse `_finite_roc` instead of repeating the guards and the finite mask, keeping its behaviour and its returned values identical.

- [ ] **Step 5: Split the classifier fit from its scoring**

Replace `evaluate_multi_feature_classifier` with a fit function plus a thin scoring wrapper, so one fitted model serves all three cutoffs:

```python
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
```

- [ ] **Step 6: Add the matched arms to the run loop**

In `run_single_feature_ablation`, add `match_reference_feature: str = "faithfulness"` to the signature, and document in the docstring that the matched arms answer "what does the classifier do at the reference feature's own operating point?".

Validate it early, beside the missing-column check:

```python
        if match_reference_feature not in cols:
            raise ValueError(
                f"match_reference_feature `{match_reference_feature}` is not "
                f"among the feature columns {cols}."
            )
```

Before the per-feature loop, open a dict that keeps each feature's chosen operating point so the matched arms can read the reference:

```python
        feature_choices: Dict[str, ThresholdChoice] = {}
```

Inside the per-feature loop, record the choice into that dict and change the threshold record to the arm-keyed shape:

```python
            feature_choices[col] = choice
            thresholds.append(
                {
                    "run": run,
                    "arm": f"{col}_only",
                    "basis": "youden",
                    **asdict(choice),
                }
            )
```

Then replace the single classifier call with the fit plus three scored arms:

```python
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
            thresholds.append(
                {"run": run, "arm": arm, "basis": basis, **asdict(choice)}
            )
```

The fixed-cutoff arm records `nan` for its train TPR and FPR because 0.5 was not selected from a curve — recording a number there would imply a selection that never happened. Note in the code comment that `_safe_json_dump` writes `NaN`, which Python reads back but strict JSON parsers reject; that is acceptable for this diagnostic file and is already true of the repo's other dumps.

- [ ] **Step 7: Run the tests to verify they pass**

Run: `./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v -W default`
Expected: 25 passed (20 from Task 1, minus the 1 deleted, plus 6 new), no warnings. Report the actual count.

- [ ] **Step 8: Add the config keys**

In the `single_feature_ablation` section of `configs/experiments/filter_training.yaml`, add below `classifier_threshold`:

```yaml
  match_reference_feature: faithfulness
  recall_at_fpr: 0.01
  partial_auc_max_fpr: 0.05
```

Then forward all three from `scripts/run_single_feature_ablation.py` into `run_single_feature_ablation`, reading them the same way the existing keys are read:

```python
        match_reference_feature=cfg["match_reference_feature"],
        recall_at_fpr=float(cfg["recall_at_fpr"]),
        partial_auc_max_fpr=float(cfg["partial_auc_max_fpr"]),
```

- [ ] **Step 9: Run the real experiment and check the invariants**

```bash
./venv/bin/python scripts/run_single_feature_ablation.py
./venv/bin/python -c "
import pandas as pd
summary = pd.read_csv('results/ragas_filter/ablation/single_feature_summary.csv')
cols = ['arm', 'roc_auc_mean', 'recall_mean', 'f1_mean', 'fpr_mean',
        'recall_at_fpr_mean', 'partial_auc_mean']
print(summary[cols].to_string(index=False))
"
```

Expected: six rows. The four original arms keep `f1_mean` 0.8763 / 0.6747 / 0.3955 / 0.8899 and `fpr_mean` 0.00546 / 0.9260 / 0.4176 / 0.0621. The `@fpr_matched` row should land near `faithfulness_only`'s FPR — prior probing put it around FPR 0.010-0.014 with recall 0.784-0.793 and F1 0.873-0.878. If any of the four original numbers moves, STOP, do not commit, and report BLOCKED with before and after values.

- [ ] **Step 10: Document the comparison in the README**

Replace the "### 3.3 Single-feature ablation" section body in `README.md` with the markdown below. The outer fence here is four backticks because the content contains its own fences — write only the inner content.

````markdown
### 3.3 Single-feature ablation

Answers the question "why three RAGAS signals instead of one?". Each feature is
given its optimal ROC threshold (Youden's J, fitted on train) and compared with
the three-feature classifier on the same test split. Reads the 3.1 feature
files; makes no API calls.

Because a false-positive rate is only meaningful relative to an operating
point, the classifier is reported three times: at the default 0.5 cutoff, at
the cutoff matching `faithfulness`'s train false-positive rate
(`@fpr_matched`), and at the cutoff matching its train recall
(`@recall_matched`). All cutoffs are selected on train only.

Two columns describe the low-false-positive band the filter deploys in:
`recall_at_fpr` is the best recall reachable within a 1% false-positive
budget, and `partial_auc` is the McClish-standardized partial AUC over
FPR <= 0.05. That standardization maps chance to 0.5 and compresses anything
worse into a thin band just beneath it, so `partial_auc` cannot show how far
below chance an arm sits — the full-range `roc_auc` column stays the honest
headline for that, and it is where `answer_relevancy` and `context_relevancy`
reveal themselves as uninformative on their own.

The `*_std` columns span three RAGAS scoring runs over the *same* rows and
split, so they measure scoring jitter, not sampling uncertainty.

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

- [ ] **Step 11: Commit**

```bash
git add src/filtering/single_feature_ablation.py tests/test_single_feature_ablation.py \
    scripts/run_single_feature_ablation.py configs/experiments/filter_training.yaml \
    README.md results/ragas_filter/ablation
git commit -m "feat: score the RAGAS classifier at the reference feature's operating point"
```

---

## Verification

After Task 2, all of the following must hold:

- `./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v -W default` passes with no warnings.
- `single_feature_summary.csv` has six rows in the documented order, each with `recall_at_fpr_mean` and `partial_auc_mean` populated.
- The four original arms' `f1_mean` and `fpr_mean` are unchanged from the values in Global Constraints.
- `single_feature_thresholds.json` has 18 records (3 runs x 6 arms), each carrying `arm` and `basis`, and no record carries a `feature` key.
- Every `@fpr_matched` record's train `fpr` is at or below the same run's `faithfulness_only` train `fpr`.
- No file under `results/ragas_filter/merged/` was modified.
