"""Audited uplift protocol and the usual alternatives it is compared with.

The claim under test: contacting the best ``phi`` share of customers by a model beats contacting
the same share at random. Its size is ``D = IG(phi) - phi * ATE``, which is also the profit of
targeting when a contact costs exactly the average effect. ``D = 0`` when the effect is the same
for everyone.

The protocol has three parts, and each can be switched off to measure what it contributes:

1. assignment audit: features that differ between the arms more than randomisation allows are
   dropped before training (``audit_features``);
2. separation: the learner is chosen on one half of the customers and evaluated on the other;
3. customer bootstrap: every replicate splits the customers anew and repeats the choice.

``claims`` returns the decision of the full inference (2 + 3) next to three alternatives: a
bootstrap on the same customers that chose the learner, the share of repeated splits with a
positive gain, and the median of the split confidence intervals (Chernozhukov et al., Generic ML).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from geomag.uplift import balance_table


def audit_features(
    x: pd.DataFrame, t: np.ndarray, alpha: float = 0.01, missing: bool = True
) -> list[str]:
    """Features whose mean or share of missing values differs between the arms.

    The Bonferroni correction covers all tests. A leak may sit in the missing values alone: in X5
    late redemption dates change who has a date at all, while the mean date stays balanced.
    """
    tables = [balance_table(x, t)]
    if missing:
        flags = x.isna()
        flags = flags.loc[:, flags.any()].astype("float32")
        tables.append(balance_table(flags, t))
    table = pd.concat(tables, ignore_index=True)
    critical = norm.isf(alpha / (2 * max(len(table), 1)))
    flagged = set(table.feature[table.z.abs() > critical]) if len(table) else set()
    return [c for c in x.columns if c in flagged]


class RankedArms:
    """One score with customers sorted once, so that weighted evaluations need only sums."""

    def __init__(self, score: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        self.order = np.argsort(-score, kind="stable")
        self.t = t[self.order].astype(float)
        self.y = y[self.order].astype(float)

    def evaluate(self, weight: np.ndarray, phi: float) -> tuple[float, float]:
        """Qini area over random targeting and ``D`` for integer customer weights."""
        w = weight[self.order].astype(float)
        treated, control = np.cumsum(w * self.t), np.cumsum(w * (1 - self.t))
        y_treated = np.cumsum(w * self.t * self.y)
        y_control = np.cumsum(w * (1 - self.t) * self.y)
        share = (treated + control) / (treated[-1] + control[-1])
        ratio = np.divide(treated, control, out=np.zeros_like(treated), where=control > 0)
        curve = y_treated - y_control * ratio
        area = float(np.sum(w * (curve - share * curve[-1])))
        k = int(np.searchsorted(share, phi))
        if treated[k] == 0 or control[k] == 0:
            return area, np.nan
        ate = y_treated[-1] / treated[-1] - y_control[-1] / control[-1]
        top = y_treated[k] / treated[k] - y_control[k] / control[k]
        return area, float(phi * (top - ate))

    def standard_error(self, weight: np.ndarray, phi: float) -> float:
        """Standard error of ``D``, i.e. of ``phi (1 - phi)`` times the top-versus-rest contrast."""
        w = weight[self.order].astype(float)
        top = np.cumsum(w) <= phi * w.sum()
        variance = 0.0
        for group in (top, ~top):
            for arm in (self.t == 1, self.t == 0):
                size = w[group & arm].sum()
                rate = np.sum(w[group & arm] * self.y[group & arm]) / size
                variance += rate * (1 - rate) / size
        return float(phi * (1 - phi) * np.sqrt(variance))


def claims(
    scores: dict[str, np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    phi: float = 0.3,
    n_boot: int = 200,
    n_splits: int = 100,
    seed: int = 0,
) -> pd.DataFrame:
    """Estimate of ``D`` and the decision "targeting works" under four ways of inference."""
    rng = np.random.default_rng(seed)
    n = len(y)
    arms = [RankedArms(s, t, y) for s in scores.values()]

    def choose(weight: np.ndarray) -> RankedArms:
        return max(arms, key=lambda a: a.evaluate(weight, phi)[0])

    def halves() -> tuple[np.ndarray, np.ndarray]:
        selection = np.zeros(n)
        selection[rng.permutation(n)[: n // 2]] = 1
        return selection, 1 - selection

    def resample(half: np.ndarray) -> np.ndarray:
        ix = np.flatnonzero(half)
        return np.bincount(rng.choice(ix, len(ix)), minlength=n)

    # the learner is chosen and evaluated on the same customers
    best = choose(np.ones(n))
    same = best.evaluate(np.ones(n), phi)[1]
    same_boot = [
        best.evaluate(np.bincount(rng.integers(0, n, n), minlength=n), phi)[1]
        for _ in range(n_boot)
    ]
    # repeated splits of the same customers
    splits, split_errors = [], []
    for _ in range(n_splits):
        selection, evaluation = halves()
        chosen = choose(selection)
        splits.append(chosen.evaluate(evaluation, phi)[1])
        split_errors.append(chosen.standard_error(evaluation, phi))
    # new split, new choice and resampled customers in every replicate
    full_boot = []
    for _ in range(n_boot):
        selection, evaluation = halves()
        full_boot.append(choose(resample(selection)).evaluate(resample(evaluation), phi)[1])

    rows = []

    def add(name: str, estimate: float, lo: float, hi: float, draws: list, claimed: bool) -> None:
        share = float(np.nanmean(np.asarray(draws) > 0))
        rows.append(
            {
                "inference": name,
                "gain": estimate,
                "lo": lo,
                "hi": hi,
                "share_positive": share,
                "claimed": bool(claimed),
            }
        )

    lo, hi = np.nanpercentile(same_boot, [2.5, 97.5])
    add("same_data", same, lo, hi, same_boot, lo > 0)
    median = float(np.nanmedian(splits))
    lo, hi = np.nanpercentile(splits, [2.5, 97.5])
    add("repeated_splits", median, lo, hi, splits, np.nanmean(np.asarray(splits) > 0) >= 0.95)
    # medians of 97.5 % split intervals give a 95 % interval (the level is halved for the splits)
    half = norm.isf(0.0125) * np.asarray(split_errors)
    lo, hi = np.nanmedian(splits - half), np.nanmedian(splits + half)
    add("median_interval", median, lo, hi, splits, lo > 0)
    lo, hi = np.nanpercentile(full_boot, [2.5, 97.5])
    add("separate_bootstrap", median, lo, hi, full_boot, lo > 0)
    return pd.DataFrame(rows)
