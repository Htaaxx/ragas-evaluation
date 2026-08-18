# Handoff: RAGAS single-feature ablation

Branch: `feat/ragas-single-feature-ablation` → PR into `main`.
Date: 2026-08-18.

## Why this exists

The professor asked: *why feed all three RAGAS signals into a classifier instead of thresholding one?*

This work answers that empirically, **without re-running RAGAS**. It reads the existing feature tables from notebook 3.1 (`results/ragas_filter/merged/merged_ragas_features_{1,2,3}.csv`), splits 80/20 with `random_state=42` (same protocol as notebook 3.2), and compares six arms on the same test split.

## How to re-run

```bash
./venv/bin/python scripts/run_single_feature_ablation.py
./venv/bin/python -m pytest tests/test_single_feature_ablation.py -v
```

Config lives in `configs/experiments/filter_training.yaml` under `single_feature_ablation`.
Core logic: `src/filtering/single_feature_ablation.py`.

Outputs:

```
results/ragas_filter/ablation/single_feature_per_run.csv
results/ragas_filter/ablation/single_feature_summary.csv
results/ragas_filter/ablation/single_feature_thresholds.json
```

## Results (mean over 3 RAGAS scoring runs, test n = 1962)

The classifier row at threshold 0.5 reproduces notebook 3.2 (`gradient_boosting`: F1 0.8900, ROC-AUC 0.9540) to within 0.0002. Protocol is correct.

| arm | threshold | roc_auc | f1 | recall | fpr | recall@FPR≤1% | partial AUC (FPR≤0.05) |
|---|---|---|---|---|---|---|---|
| faithfulness_only | 1.000 | 0.900 | 0.876 | 0.784 | **0.005** | 0.788 | 0.871 |
| answer_relevancy_only | 0.141 | **0.452** | 0.675 | 0.977 | 0.926 | 0.002 | 0.494 |
| context_relevancy_only | 0.357 | **0.478** | 0.396 | 0.388 | 0.418 | 0.000 | 0.498 |
| ragas_3feature_classifier (cutoff 0.5) | 0.500 | **0.954** | **0.890** | 0.851 | 0.062 | 0.786 | 0.874 |
| classifier @ faithfulness FPR | 0.670 | 0.954 | 0.875 | 0.787 | 0.012 | 0.786 | 0.874 |
| classifier @ faithfulness recall | 0.833 | 0.954 | 0.875 | 0.782 | 0.007 | 0.786 | 0.874 |

`*_std` is RAGAS scoring jitter on the **same** rows and split, not sampling uncertainty. Do not write it as a confidence interval.

## What you can tell the professor

**Supported, strongly**

1. Two of the three signals are useless on their own. `answer_relevancy` (AUC 0.452) and `context_relevancy` (AUC 0.478) are worse than chance. Their “optimal” Youden thresholds are noise (Youden J ≈ 0.007–0.011). That is a complete answer to “why not just threshold *that* one signal?”.
2. Three features **rank** answers better than any single signal. Full-range AUC 0.954 vs 0.900 / 0.452 / 0.478. This number is threshold-free and not close.

**Not supported — do not claim this**

“Three features make a better *filter* than faithfulness alone.”

At the thesis’s low-FPR operating point, they do not:

- Faithfulness’s Youden threshold is exactly **1.0** in all three runs. Because 39% of rows have `faithfulness == 1.0`, the rule is really `faithfulness == 1.0`. It accepts ~39% of answers at FPR 0.005, F1 0.876.
- When the classifier is forced onto the same FPR budget (`@fpr_matched`), it lands at FPR 0.012, recall 0.787, F1 0.875 — statistically indistinguishable from faithfulness, at roughly 2× the false-accept rate.
- `recall@FPR≤1%` is 0.788 (faithfulness) vs 0.786 (classifier). Partial AUC in FPR ≤ 0.05 is 0.871 vs 0.874. Same story.

The first table (classifier at default 0.5) looked like the classifier won on F1 (0.890 vs 0.876) and lost badly on FPR (0.062 vs 0.005). That comparison is unfair: the two arms sit at different points on their ROC curves. The matched rows are the ones to show.

## The honest argument that still holds

Faithfulness offers **one** usable operating point (`== 1.0`) and cannot trade precision for recall inside the low-FPR band. The classifier sweeps the whole curve, so you can pick a different FPR/recall trade-off if the deployment target changes. Ranking quality (AUC 0.954) is also genuinely better.

That is a tunability + ranking argument, not a “strictly better filter at the thesis operating point” argument. A reviewer who asks the question strictly still does not have a win on FPR or on F1-at-matched-FPR.

## What would strengthen it further (not done)

These were offered and not selected:

- A two-feature arm (`faithfulness` + one other) to show complementarity rather than assert it. The AUC gain could equally come from the classifier being more flexible on the one informative feature.
- Paired per-run comparison instead of mean ± std over three non-independent runs.

## What shipped

| Path | Role |
|---|---|
| `src/filtering/single_feature_ablation.py` | Youden threshold, single-feature arms, classifier fit-once / score-thrice, matched FPR/recall cutoffs, low-FPR diagnostics |
| `scripts/run_single_feature_ablation.py` | Thin CLI; reads YAML; never prints, only logs |
| `configs/experiments/filter_training.yaml` | `single_feature_ablation` section |
| `tests/test_single_feature_ablation.py` | 25 tests (train-only thresholds, train-median imputation, no sign-flip, inf-sentinel guard, six-arm order) |
| `results/ragas_filter/ablation/` | The three result files above |
| `docs/superpowers/specs/2026-08-18-ragas-single-feature-ablation-design.md` | Design |
| `docs/superpowers/plans/2026-08-18-ragas-single-feature-ablation.md` | Implementation plan (phase 1) |
| `docs/superpowers/plans/2026-08-18-ragas-ablation-matched-operating-points.md` | Implementation plan (phase 2) |

Never calls RAGAS. Does not modify anything under `results/ragas_filter/merged/`.
