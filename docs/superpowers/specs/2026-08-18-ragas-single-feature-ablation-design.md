# RAGAS Single-Feature Ablation — Design

Date: 2026-08-18

## Problem

The thesis pipeline feeds three black-box RAGAS signals (`faithfulness`,
`answer_relevancy`, `context_relevancy`) into a supervised sklearn classifier
that accepts or rejects a generated answer. A reviewer asked why all three
signals plus a classifier are needed instead of thresholding a single signal.

This experiment answers that question with numbers: give each individual
feature its best possible single threshold, evaluate it on the same test split
as the trained three-feature classifier, and report the gap.

## Non-goals

- No RAGAS re-computation. The experiment reads the existing feature
  checkpoints only.
- No pairwise (two-feature) ablation.
- No per-class or per-dataset breakdown in the reported table.

## Data protocol

Follows notebook `3.2_filter-training.ipynb` exactly so results are comparable
to the numbers already in `results/ragas_filter/merged/average_results.csv`.

| Item | Value |
|------|-------|
| Inputs | `results/ragas_filter/merged/merged_ragas_features_{1,2,3}.csv` |
| Features | `faithfulness`, `answer_relevancy`, `context_relevancy` |
| Label | `label` (1 = faithful/accepted, 0 = hallucinated/rejected) |
| Split | `train_test_split(X, y, test_size=0.2, random_state=42)`, no stratify |
| Runs | 3 (one per feature file), aggregated as mean ± std |
| Missing values | Imputed with the **train** median, matching `SimpleImputer(strategy="median")` in the 3.2 pipelines |

Run 2 contains one missing `faithfulness` value; median imputation covers it.

Rows are split at row level (not by base question ID). This mirrors the 3.2
protocol, which is the protocol the reviewer's question is about. The stricter
base-ID protocol used for DeBERTa is intentionally out of scope here.

## Threshold selection

For each feature, on the **train** portion of each run:

1. Compute the ROC curve with `sklearn.metrics.roc_curve(y_train, feature)`.
2. Pick the operating point maximizing Youden's J = `TPR - FPR`.
3. Freeze that threshold; the decision rule is `score >= threshold -> accept`.
4. Apply the frozen threshold to the test portion to compute the point metrics.

`roc_auc` is reported on test and is threshold-independent, so it measures the
raw separability of a single signal.

Feature scores are never sign-flipped, even if a feature's AUC falls below 0.5.
Flipping based on observed labels would be data snooping and would weaken the
argument the table is meant to support.

## Comparison arms

Four arms per run, all evaluated on the identical test split of that run:

| Arm | Description |
|-----|-------------|
| `faithfulness_only` | Single feature, Youden threshold |
| `answer_relevancy_only` | Single feature, Youden threshold |
| `context_relevancy_only` | Single feature, Youden threshold |
| `ragas_3feature_classifier` | `gradient_boosting` pipeline from `get_default_models(42)`, all three features, default 0.5 probability cutoff |

`gradient_boosting` is the arm chosen because it was the best model in notebook
3.2 (F1 ≈ 0.890, ROC-AUC ≈ 0.954 averaged over the three runs).

`models/` is gitignored and currently empty, so the classifier is retrained
in-process with `random_state=42`. Being deterministic, it reproduces the
existing 3.2 numbers rather than introducing a new result.

## Reported columns

`arm`, `threshold`, `roc_auc`, `accuracy`, `precision`, `recall`, `f1`, `fpr`.

For single-feature arms, `threshold` is the Youden point on the raw feature
value and `roc_auc` ranks by that feature. For the classifier arm, `threshold`
is 0.5 and `roc_auc` ranks by `predict_proba(X_test)[:, 1]`.

`fpr` is the fraction of hallucinated answers that get accepted. It is included
because minimizing false positives is the thesis north-star metric, and "one
signal lets through N% of hallucinations" is a more direct answer to the
reviewer than F1.

## Outputs

Written to `results/ragas_filter/ablation/`:

| File | Contents |
|------|----------|
| `single_feature_per_run.csv` | 3 runs x 4 arms, raw metrics |
| `single_feature_summary.csv` | Mean ± std per arm — the table for the reviewer |
| `single_feature_thresholds.json` | Selected threshold plus ROC point (TPR, FPR, Youden J) per run and feature, for reproducibility |

## Code structure

### `src/filtering/single_feature_ablation.py`

Roughly 200 lines, within the repository's 500-line limit.

- `ThresholdChoice` — dataclass: `threshold`, `tpr`, `fpr`, `youden_j`
- `select_threshold_youden(scores, labels) -> ThresholdChoice`
- `ArmResult` — dataclass holding one arm's metrics for one run
- `evaluate_single_feature(...) -> ArmResult`
- `evaluate_multi_feature_classifier(...) -> ArmResult` — uses
  `get_default_models(42)["gradient_boosting"]` from `src/helper.py` so the
  model definition is not duplicated
- `run_single_feature_ablation(...) -> AblationResult` — loops the runs and
  returns `per_run_df`, `summary_df`, and the threshold records

Each function has a single responsibility and takes explicit arguments, so the
threshold logic can be unit-tested without touching the filesystem.

### `scripts/run_single_feature_ablation.py`

Thin entry point. Reads a new `single_feature_ablation` section from
`configs/experiments/filter_training.yaml` (features directory, number of runs,
test size, seed, classifier name, output directory) via
`src.filtering.config_loader`, with CLI flags to override. No hardcoded
thresholds or paths, per the repository configuration rules.

### `tests/test_single_feature_ablation.py`

- Youden selection returns a separating threshold on perfectly separable data
- Thresholds are computed from train only; test labels do not influence them
- The summary table contains all four arms with the expected columns

## Runtime and cost

Estimated under 10 seconds total: import overhead dominates, plus roughly one
second per `gradient_boosting` fit on 7,845 rows and three features. No API
calls, no GPU, no RAGAS invocation, zero monetary cost.

The estimate is not measured. No Python environment on the development machine
has `scikit-learn` installed, so the benchmark could not be run; the numbers
come from the workload size.

Dependencies needed: `pandas`, `numpy`, `scikit-learn`, `pyyaml`. Installing the
full `requirements.txt` is unnecessary because `torch`, `transformers`, and
`ragas` are not used by this experiment.

## Interpretation

The expected outcome is that each single feature, even at its optimal
threshold, trails the three-feature classifier — showing the signals are
complementary rather than redundant. Should a single feature come close, the
table will say so; the experiment is designed to report the honest gap rather
than to guarantee a particular conclusion.
