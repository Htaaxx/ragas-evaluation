#!/usr/bin/env python
"""Compare single RAGAS features against the three-feature filter.

Reads the feature tables produced by notebook 3.1 and never calls RAGAS.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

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

    features_dir = args.features_dir or cfg["features_dir"]
    n_runs = args.n_runs or int(cfg["n_runs"])
    test_size = args.test_size or float(cfg["test_size"])
    seed = args.seed or int(cfg["seed"])
    model_name = args.model or cfg["model"]
    output_dir = args.output_dir or cfg["output_dir"]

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
