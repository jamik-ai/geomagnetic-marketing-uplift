"""Do intervals with fixed models understate the uncertainty? A bootstrap that retrains everything.

One outer division of X5 (60/20/20). ``fixed``: only the test customers are resampled, as in the
main tables. ``retrained``: customers are resampled inside every part, all six learners are trained
again, the learner and the coverage are chosen again. No customer gets into two parts. The ratio of
the two standard deviations shows what the main intervals leave out.

Replicates are saved, so an interrupted run resumes.

Usage: python scripts/34_retrain_bootstrap.py [--reps 100]
Result: reports/results/nested_retrained.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from geomag.config import load_config
from geomag.datasets import x5_uplift_data
from geomag.evaluate import COSTS, GRID, Ranking, bootstrap_weights, break_even, economic_gain
from geomag.io import save_table
from geomag.nested import grid_position, outer_split
from geomag.paths import get_paths
from geomag.uplift import LEARNERS, fit_learners, lgbm_params, scores_fingerprint

AT30, AT1 = grid_position(0.3), int(np.argmin(np.abs(COSTS - 1.0)))


def strategy(x, t, y, train, validation, test, params) -> tuple[np.ndarray, np.ndarray]:
    """Train, choose the learner and the coverage; scores for ``test`` and coverage positions."""
    models = fit_learners(x.iloc[train], t[train], y[train], params, 0)
    val = {
        m: Ranking(s, t[validation], y[validation]).evaluate()
        for m, s in models.predict(x.iloc[validation]).items()
        if m in LEARNERS
    }
    best = max(val, key=lambda m: val[m][0])
    ig = val[best][1] / val[best][1][-1]
    position = np.nanargmax(ig[None, :] - COSTS[:, None] * GRID, axis=1)
    return models.predict(x.iloc[test])[best], position


def statistics(ranking: Ranking, position: np.ndarray, weight=None) -> dict[str, float]:
    ig = ranking.gain(weight)
    ig = ig / ig[-1]
    gain = economic_gain(ig[position], 1.0, GRID[position], COSTS, "best")
    return {
        "share_at_30": ig[AT30],
        "gain_at_1": gain[AT1],
        "break_even": break_even(COSTS, gain),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cfg = load_config()["uplift"]
    parser.add_argument("--reps", type=int, default=cfg["nested"]["retrain_replicates"])
    args = parser.parse_args()
    params = lgbm_params(cfg["x5"]["learning"], cfg["seed"])
    x, t, y = x5_uplift_data()
    folder = get_paths().interim / "retrain" / scores_fingerprint(x, params, t, y, 5, 0)
    folder.mkdir(parents=True, exist_ok=True)
    parts = outer_split(t, y, 0, cfg["seed"])
    scores, position = strategy(x, t, y, *parts, params)
    test = parts[2]
    ranking = Ranking(scores, t[test], y[test])
    point = statistics(ranking, position)
    rng = np.random.default_rng([cfg["seed"], 34])
    fixed = pd.DataFrame(
        [statistics(ranking, position, bootstrap_weights(len(test), rng)) for _ in range(2000)]
    )
    retrained = []
    for rep in range(args.reps):
        saved = folder / f"rep{rep}.json"
        if not saved.exists():
            draw = np.random.default_rng([cfg["seed"], 340, rep])
            tr, va, te = (draw.choice(p, len(p)) for p in parts)
            s, k = strategy(x, t, y, tr, va, te, params)
            pd.Series(statistics(Ranking(s, t[te], y[te]), k)).to_json(saved)
            print(f"{rep + 1}/{args.reps}", flush=True)
        retrained.append(pd.read_json(saved, typ="series"))
    retrained = pd.DataFrame(retrained).astype(float)
    rows = []
    for column in ("share_at_30", "gain_at_1"):
        for version, draws in (("fixed", fixed), ("retrained", retrained)):
            rows.append(
                {
                    "statistic": column,
                    "version": version,
                    "replicates": len(draws),
                    "point": point[column],
                    "mean": draws[column].mean(),
                    "sd": draws[column].std(),
                    "ci_lo": draws[column].quantile(0.025),
                    "ci_hi": draws[column].quantile(0.975),
                    "sd_ratio": draws[column].std() / fixed[column].std(),
                }
            )
    table = pd.DataFrame(rows)
    save_table(table, "nested_retrained", decimals=4)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
