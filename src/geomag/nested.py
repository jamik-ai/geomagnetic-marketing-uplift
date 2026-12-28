"""Evaluation of uplift targeting on customers that took no part in any decision.

In the usual protocol (``geomag.uplift.run_experiment``) every score is out of fold, but the model
that scored the selection half was trained on customers of the evaluation half, so the two halves
are not independent. Here every outer fold splits the customers 60/20/20:

* train: the assignment audit (if any) and all models;
* validation: the choice of the learner and of the coverage for every contact cost;
* test: evaluation of the frozen strategy, once.

The five test parts do not overlap and cover all customers. Intervals come from resampling the test
customers with the strategies fixed, so the bootstrap statistic is exactly the reported one.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from geomag.evaluate import (
    COSTS,
    GRID,
    Ranking,
    bootstrap_weights,
    economic_gain,
)
from geomag.uplift import LEARNERS, fit_learners, scores_fingerprint

OUTER = 5


def outer_split(
    t: np.ndarray, y: np.ndarray, fold: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train (60 %), validation (20 %) and test (20 %) customers of the outer fold ``0..4``."""
    from sklearn.model_selection import StratifiedKFold

    folds = StratifiedKFold(OUTER, shuffle=True, random_state=seed).split(t, t * 2 + y)
    parts = [te for _, te in folds]
    test, validation = parts[fold], parts[(fold + 1) % OUTER]
    train = np.setdiff1d(np.arange(len(y)), np.r_[test, validation])
    return train, validation, test


def rfm_segments(train: pd.DataFrame, other: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """RFM segment numbers and the total score; terciles are taken from the training customers.

    Columns are recency-like activity, frequency and money, each "more is better".
    """
    segment, total = np.zeros(len(other), int), np.zeros(len(other))
    for col in train.columns:
        edges = np.nanquantile(train[col].to_numpy(float), [1 / 3, 2 / 3])
        level = np.searchsorted(edges, np.nan_to_num(other[col].to_numpy(float), nan=-np.inf))
        segment, total = segment * 3 + level, total + level
    return segment, total


def fold_scores(
    x: pd.DataFrame,
    t: np.ndarray,
    y: np.ndarray,
    rfm: pd.DataFrame,
    params: dict,
    fold: int,
    seed: int = 0,
    audit: Callable[[pd.DataFrame, np.ndarray], list[str]] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, np.ndarray]:
    """Scores of all learners and rules for the validation and test customers of one outer fold.

    Keys: ``val`` and ``test`` (customer numbers), ``val/<method>``, ``test/<method>``,
    ``seconds/<method>`` (training time) and ``dropped`` (number of audited-out features).
    """
    cache = None
    if cache_dir is not None:
        tag = scores_fingerprint(x, params, t, y, OUTER, seed)
        rule = "audit2" if audit else "plain"  # 2: missing values are audited too
        cache = Path(cache_dir) / f"nested_{rule}_seed{seed}_fold{fold}_{tag}.npz"
        if cache.exists():
            return dict(np.load(cache))
    train, validation, test = outer_split(t, y, fold, seed)
    rng = np.random.default_rng([seed, fold, 17])
    dropped = audit(x.iloc[train], t[train]) if audit else []
    xt = x.iloc[train].drop(columns=dropped)
    models = fit_learners(xt, t[train], y[train], params, seed)
    del xt
    out: dict[str, np.ndarray] = {
        "val": validation,
        "test": test,
        "dropped": np.array(len(dropped)),
    }
    seconds = dict(models.seconds)
    start = time.perf_counter()
    seg_train, _ = rfm_segments(rfm.iloc[train], rfm.iloc[train])
    tt, yt = t[train], y[train]
    effect = {
        s: yt[(seg_train == s) & (tt == 1)].mean() - yt[(seg_train == s) & (tt == 0)].mean()
        for s in np.unique(seg_train)
        if len(np.unique(tt[seg_train == s])) == 2
    }
    seconds["rfm_uplift"] = seconds["rfm_score"] = time.perf_counter() - start
    seconds["random"] = 0.0
    for part, rows in (("val", validation), ("test", test)):
        predicted = models.predict(x.iloc[rows].drop(columns=dropped))
        noise = rng.random(len(rows))
        segment, total = rfm_segments(rfm.iloc[train], rfm.iloc[rows])
        predicted["rfm_score"] = total + 1e-3 * noise  # ties are broken at random
        predicted["rfm_uplift"] = pd.Series(segment).map(effect).fillna(0).to_numpy() + 1e-9 * noise
        predicted["random"] = noise
        for method, score in predicted.items():
            out[f"{part}/{method}"] = np.asarray(score, dtype=float)
    for method, value in seconds.items():
        out[f"seconds/{method}"] = np.array(value)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **out)
    return out


def grid_position(phi: float) -> int:
    return int(np.argmin(np.abs(GRID - phi)))


@dataclass(frozen=True)
class Strategy:
    """Who is mailed: a scoring method per fold and the coverage per fold and contact cost."""

    methods: list[str]
    position: np.ndarray  # (folds, costs), positions in GRID

    @property
    def phi(self) -> np.ndarray:
        return GRID[self.position].mean(axis=0)


class NestedEvaluation:
    """Frozen strategies of the outer folds and their bootstrap on the test customers."""

    def __init__(self, folds: list[dict[str, np.ndarray]], t: np.ndarray, y: np.ndarray) -> None:
        self.folds, self.t, self.y = folds, t, y
        self.validation, self.chosen = [], []
        for f in folds:
            v = f["val"]
            stats = {
                m.removeprefix("val/"): Ranking(f[m], t[v], y[v]).evaluate()
                for m in f
                if m.startswith("val/")
            }
            self.validation.append(stats)
            self.chosen.append(max(LEARNERS, key=lambda m: stats[m][0]))

    def coverage(self, methods: list[str], costs: np.ndarray = COSTS) -> np.ndarray:
        """Coverage chosen on validation for every fold and cost, as positions in ``GRID``."""
        rows = []
        for stats, method in zip(self.validation, methods, strict=True):
            ig = stats[method][1]
            rows.append(np.nanargmax((ig / ig[-1])[None, :] - costs[:, None] * GRID, axis=1))
        return np.array(rows)

    def strategy(self, method: str = "chosen", phi: float | None = None) -> Strategy:
        """Strategy fixed before the test: learner (or the validation choice) and coverage."""
        methods = self.chosen if method == "chosen" else [method] * len(self.folds)
        if phi is None:
            return Strategy(methods, self.coverage(methods))
        return Strategy(methods, np.full((len(self.folds), len(COSTS)), grid_position(phi)))

    def same_data_strategy(self, phi: float | None = None) -> Strategy:
        """Usual protocol: the learner (and coverage) that look best on the test customers."""
        stats = {m: [self._test(i, m).evaluate() for i in range(len(self.folds))] for m in LEARNERS}
        best = max(LEARNERS, key=lambda m: np.mean([v[0] for v in stats[m]]))
        methods = [best] * len(self.folds)
        if phi is not None:
            return Strategy(methods, np.full((len(self.folds), len(COSTS)), grid_position(phi)))
        ig = np.nanmean([v[1] for v in stats[best]], axis=0)
        k = np.nanargmax((ig / ig[-1])[None, :] - COSTS[:, None] * GRID, axis=1)
        return Strategy(methods, np.tile(k, (len(self.folds), 1)))

    def _test(self, fold: int, method: str) -> Ranking:
        f = self.folds[fold]
        return Ranking(f[f"test/{method}"], self.t[f["test"]], self.y[f["test"]])

    def run(
        self, strategies: dict[str, Strategy], n_boot: int, seed: int = 0
    ) -> dict[str, dict[str, dict[str, np.ndarray]]]:
        """Point estimates and bootstrap draws of frozen strategies on the test customers.

        For each strategy: ``qini`` (mean over folds), ``share`` (IG(phi)/ATE on ``GRID``), ``ate``,
        ``gain`` (profit over the better of mailing everyone and no one, in units of the average
        effect, for every contact cost). Every replicate resamples the customers of each test part
        once for all strategies, so differences between strategies are paired.
        """
        folds = range(len(self.folds))
        used = [{s.methods[f] for s in strategies.values()} for f in folds]
        ranked = [{m: self._test(f, m) for m in used[f]} for f in folds]
        rng = np.random.default_rng([seed, 31])
        names = ("qini", "share", "ate", "gain")

        def statistics(weights: list[np.ndarray | None]) -> dict[str, tuple]:
            cached = [
                {m: r.evaluate(w) for m, r in ranked[f].items()}
                for f, w in zip(folds, weights, strict=True)
            ]
            out = {}
            for name, s in strategies.items():
                values = [cached[f][s.methods[f]] for f in folds]
                ig = np.array([v[1] for v in values])
                ate = ig[:, -1].mean()
                target = np.mean([ig[f, s.position[f]] for f in folds], axis=0) / ate
                gain = economic_gain(target, 1.0, s.phi, COSTS, "best")
                out[name] = (np.mean([v[0] for v in values]), np.nanmean(ig, 0) / ate, ate, gain)
            return out

        point = statistics([None] * len(self.folds))
        draws = [
            statistics([bootstrap_weights(len(f["test"]), rng) for f in self.folds])
            for _ in range(n_boot)
        ]
        return {
            name: {
                "point": {k: np.asarray(point[name][i]) for i, k in enumerate(names)},
                "boot": {k: np.array([d[name][i] for d in draws]) for i, k in enumerate(names)},
            }
            for name in strategies
        }
