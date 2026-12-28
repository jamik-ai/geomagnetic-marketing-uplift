"""Scores for the evaluation on independent test customers (60/20/20, five outer folds).

One run trains one outer fold of one feature set and saves its scores, so that a large experiment
fits into little memory and can be resumed; without ``--fold`` it trains all missing folds. The
tables are written by scripts 30 and 31.

Usage: python scripts/29_nested_scores.py [--dataset x5] [--features clean] [--seed 0] [--fold 0]
Result: data/interim/nested/<dataset>/<features>/*.npz
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from geomag.config import load_config
from geomag.datasets import FEATURE_SETS, leak_experiment, rfm_columns
from geomag.nested import OUTER, fold_scores
from geomag.paths import get_paths
from geomag.protocol import audit_features
from geomag.uplift import lgbm_params


def nested_folds(
    name: str, features: str, seed: int = 0, only_fold: int | None = None
) -> tuple[list[dict[str, np.ndarray]], np.ndarray, np.ndarray]:
    """Scores of the outer folds (from the cache if they are there), assignment and outcome."""
    up = load_config()["uplift"]
    x, t, y = leak_experiment(name, features)
    rfm = rfm_columns(name, x)
    out = []
    for fold in range(OUTER) if only_fold is None else [only_fold]:
        start = time.perf_counter()
        scores = fold_scores(
            x,
            t,
            y,
            rfm,
            lgbm_params(up[name]["learning"], up["seed"]),
            fold,
            seed,
            audit=audit_features if features == "audited" else None,
            cache_dir=get_paths().interim / "nested" / name / features,
        )
        # fewest receipts first, no model at all; ties are broken at random
        rng = np.random.default_rng([seed, fold, 25])
        for part in ("val", "test"):
            receipts = rfm.f.to_numpy(float)[scores[part]]
            scores[f"{part}/rare_buyers"] = -(receipts + rng.random(len(receipts)))
        scores["seconds/rare_buyers"] = np.array(0.0)
        out.append(scores)
        print(
            f"{name}/{features} seed {seed} fold {fold}: {time.perf_counter() - start:.0f} s",
            flush=True,
        )
    return out, t, y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(FEATURE_SETS))
    parser.add_argument("--features")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fold", type=int, choices=range(OUTER))
    args = parser.parse_args()
    for name in [args.dataset] if args.dataset else FEATURE_SETS:
        for features in [args.features] if args.features else FEATURE_SETS[name]:
            nested_folds(name, features, args.seed, args.fold)


if __name__ == "__main__":
    main()
