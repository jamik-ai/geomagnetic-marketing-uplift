"""Does the median interval change when the models are retrained on every split?

``geomag.protocol`` takes out-of-fold scores computed once and only repeats the choice and the
evaluation of the learner. Generic ML (Chernozhukov et al.) trains the models anew on one part of
every split. Here both versions get the same simulated experiments (``draw`` of script 26):

* ``fixed``: scores computed once, as in ``geomag.protocol.claims``;
* ``retrained``: for every split the models are trained, and the learner is chosen, on one half of
  the customers (3-fold cross-validation inside it); the other half only evaluates.

Usage: python scripts/28_generic_ml_retrained.py [--reps 120] [--splits 20] [--jobs 2]
Result: reports/results/generic_ml_retrained.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold

from geomag.io import save_table
from geomag.paths import get_paths
from geomag.protocol import RankedArms
from geomag.uplift import class_transform_target

sim = import_module("26_protocol_simulation")
PHI, FOLDS = 0.3, 3
SCENARIOS = [
    ("placebo", 0.0),
    ("leak", 0.1),
    ("effect", 0.06),
    ("leak", 0.2),
    ("assignment", 0.2),
]


def half_scores(x: np.ndarray, t: np.ndarray, y: np.ndarray, first: np.ndarray, seed: int):
    """Scores of both learners from models that never see the second half."""
    import lightgbm as lgb

    params = {**sim.PARAMS, "random_state": seed}
    out = {"T-learner": np.zeros(len(y)), "Class-transform": np.zeros(len(y))}
    second = ~first
    ix = np.flatnonzero(first)
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(ix, t[ix] * 2 + y[ix])
    for tr, te in folds:
        tr, te = ix[tr], ix[te]
        fits = [
            lgb.LGBMClassifier(**params).fit(x[tr][t[tr] == a], y[tr][t[tr] == a]) for a in (1, 0)
        ]
        z, w = class_transform_target(t[tr], y[tr])
        transform = lgb.LGBMClassifier(**params).fit(x[tr], z, sample_weight=w)
        for rows, share in ((te, 1.0), (np.flatnonzero(second), 1 / FOLDS)):
            p1, p0 = (m.predict_proba(x[rows])[:, 1] for m in fits)
            out["T-learner"][rows] += share * (p1 - p0)
            out["Class-transform"][rows] += share * transform.predict_proba(x[rows])[:, 1]
    return out


def replicate(task: tuple[str, float, int, int]) -> list[dict]:
    scenario, strength, rep, n_splits = task
    x, t, y = sim.draw(scenario, strength, sim.SMALL, rep)
    fixed = sim.fast_scores(x, t, y, rep)
    xv = x.to_numpy(float)
    rng = np.random.default_rng([rep, 28])
    draws: dict[str, list] = {"fixed": [], "retrained": []}
    for split in range(n_splits):
        first = np.zeros(len(y), bool)
        first[rng.permutation(len(y))[: len(y) // 2]] = True
        for version, scores in (
            ("fixed", fixed),
            ("retrained", half_scores(xv, t, y, first, rep * 1000 + split)),
        ):
            arms = [RankedArms(s, t, y) for s in scores.values()]
            best = max(arms, key=lambda a: a.evaluate(first, PHI)[0])
            draws[version].append((best.evaluate(~first, PHI)[1], best.standard_error(~first, PHI)))
    rows = []
    for version, values in draws.items():
        gain, error = np.array(values).T
        lo = np.median(gain - norm.isf(0.0125) * error)
        rows.append(
            {
                "scenario": scenario,
                "strength": strength,
                "version": version,
                "claimed": lo > 0,
                "gain": np.median(gain),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=120)
    parser.add_argument("--splits", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    pool_file = get_paths().interim / "x5_control_pool.parquet"  # written by script 26
    tasks = [(s, k, rep, args.splits) for rep in range(args.reps) for s, k in SCENARIOS]
    rows = []
    with ProcessPoolExecutor(args.jobs, initializer=sim.init, initargs=(str(pool_file),)) as pool:
        for i, part in enumerate(pool.map(replicate, tasks), 1):
            rows += part
            if i % 40 == 0:
                print(f"{i}/{len(tasks)}", flush=True)
    d = pd.DataFrame(rows)
    out = d.groupby(["scenario", "strength", "version"], sort=False).agg(
        replications=("claimed", "size"), claim_rate=("claimed", "mean"), gain_mean=("gain", "mean")
    )
    out["claim_rate_se"] = np.sqrt(out.claim_rate * (1 - out.claim_rate) / out.replications)
    save_table(out.reset_index(), "generic_ml_retrained", decimals=4)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
