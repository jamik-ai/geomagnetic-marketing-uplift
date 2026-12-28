"""Evaluation of targeting rules with customer weights: Qini, gain curve, profit and intervals.

Everything here works on scores that are already computed. Bootstrap replicates are integer
customer weights, so every rule is sorted once, and two rules compared under the same weights are
compared on the same resampled customers (paired bootstrap).
"""

from __future__ import annotations

import numpy as np

GRID = np.round(np.linspace(0.01, 1.0, 100), 2)  # coverage phi
COSTS = np.round(np.linspace(0.0, 1.5, 31), 3)  # contact cost as a share of the average effect
BASELINES = ("mass", "best")


def economic_gain(
    ig_target: np.ndarray | float,
    ig_all: np.ndarray | float,
    phi: np.ndarray | float,
    cost: np.ndarray | float,
    baseline: str,
) -> np.ndarray | float:
    """Profit of mailing the share ``phi`` minus the profit of the baseline.

    ``ig_target`` is IG(phi), ``ig_all`` is the average effect IG(1); ``cost`` is in the same units.
    Baselines: ``mass`` mails everyone, ``best`` is the better of mailing everyone and no one. They
    coincide while a contact costs less than the average effect.
    """
    if baseline not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}")
    mass = np.asarray(ig_all) - cost
    reference = np.maximum(mass, 0.0) if baseline == "best" else mass
    return ig_target - np.asarray(cost) * phi - reference


class Ranking:
    """One targeting score with customers sorted once; statistics accept customer weights."""

    def __init__(self, score: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        self.order = np.argsort(-np.asarray(score), kind="stable")
        s = np.asarray(score)[self.order]
        self.t = np.asarray(t)[self.order].astype(float)
        self.y = np.asarray(y)[self.order].astype(float)
        self.ty, self.cy = self.t * self.y, (1 - self.t) * self.y
        self.ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # last customer of every tie

    def evaluate(
        self, weight: np.ndarray | None = None, grid: np.ndarray = GRID
    ) -> tuple[float, np.ndarray]:
        """Qini coefficient (as in scikit-uplift) and IG on ``grid``."""
        w = np.ones(len(self.t)) if weight is None else np.asarray(weight)[self.order].astype(float)
        total, treated = np.cumsum(w), np.cumsum(w * self.t)
        y_t, y_c = np.cumsum(w * self.ty), np.cumsum(w * self.cy)
        return self._qini(total, treated, y_t, y_c), self._gain(total, treated, y_t, y_c, grid)

    def qini(self, weight: np.ndarray | None = None) -> float:
        return self.evaluate(weight, GRID[-1:])[0]

    def gain(self, weight: np.ndarray | None = None, grid: np.ndarray = GRID) -> np.ndarray:
        return self.evaluate(weight, grid)[1]

    def _qini(self, total, treated, y_t, y_c) -> float:
        n, n_t, yt, yc = total[-1], treated[-1], y_t[-1], y_c[-1]
        e = self.ends
        control = total[e] - treated[e]
        ratio = np.divide(treated[e], control, out=np.zeros(len(e)), where=control > 0)
        curve = np.r_[0.0, y_t[e] - y_c[e] * ratio]
        x = np.r_[0.0, total[e]]
        area = np.sum(np.diff(x) * (curve[1:] + curve[:-1])) / 2
        final = yt - yc * n_t / (n - n_t)
        # perfect order: treated buyers, customers without a purchase, control buyers
        perfect = yt * yt / 2 + (n - yc - yt) * yt + yc * (yt + final) / 2
        return float((area - n * final / 2) / (perfect - n * final / 2))

    @staticmethod
    def _gain(total, treated, y_t, y_c, grid) -> np.ndarray:
        n = total[-1]
        k = np.searchsorted(total, np.asarray(grid) * n * (1 + 1e-12), side="right") - 1
        k = np.maximum(k, 0)
        n_t, n_c = treated[k], total[k] - treated[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            return (y_t[k] / n_t - y_c[k] / n_c) * grid


def bootstrap_weights(n: int, rng: np.random.Generator) -> np.ndarray:
    """How many times each of ``n`` customers is drawn in one bootstrap replicate."""
    return np.bincount(rng.integers(0, n, n), minlength=n)


def simultaneous_band(
    point: np.ndarray, boot: np.ndarray, level: float = 0.95
) -> tuple[np.ndarray, np.ndarray, float]:
    """Band that covers the whole curve with probability ``level`` (sup-t bootstrap).

    ``boot`` has one replicate per row. Points where the statistic does not vary keep zero width.
    """
    se = boot.std(axis=0, ddof=1)
    vary = se > 1e-12
    if not vary.any():
        return point.copy(), point.copy(), 0.0
    t_max = np.max(np.abs(boot[:, vary] - point[vary]) / se[vary], axis=1)
    critical = float(np.quantile(t_max, level))
    return point - critical * se, point + critical * se, critical


def break_even(costs: np.ndarray, gain: np.ndarray, upper: float = 1.0) -> float:
    """Lowest cost from which the gain stays positive up to ``upper`` (``inf`` if it never does).

    The crossing is interpolated linearly between the points of the grid.
    """
    keep = costs <= upper + 1e-9
    c, g = costs[keep], gain[keep]
    if g[-1] <= 0:
        return np.inf
    below = np.flatnonzero(g <= 0)
    if len(below) == 0:
        return float(c[0])
    i = below[-1]
    return float(c[i] + (c[i + 1] - c[i]) * (-g[i]) / (g[i + 1] - g[i]))


def two_sided_p(draws: np.ndarray) -> float:
    """Bootstrap p-value of a zero difference (twice the smaller tail, never exactly zero)."""
    b = len(draws)
    tail = min((draws <= 0).sum(), (draws >= 0).sum())
    return float(min(1.0, 2 * (tail + 1) / (b + 1)))


# ------------------------------------------------------------------ repeated half splits


class SplitTables:
    """Counts by customer chunk and score bin, so that a half split costs a sum over chunks.

    Customers are assigned at random to ``chunks`` groups; a half split takes half of them. Scores
    enter through ``bins`` quantile bins (0.2 % of customers each), which is finer than ``GRID``.
    """

    def __init__(self, scores, t, y, rng, chunks: int = 40, bins: int = 500) -> None:
        n = len(y)
        self.shape = (chunks, bins, 4)
        chunk = rng.permutation(n) % chunks
        cell = 2 * np.asarray(t).astype(int) + np.asarray(y).astype(int)
        self.codes = []
        for s in scores:
            rank = np.empty(n, int)
            rank[np.argsort(-s, kind="stable")] = np.arange(n)
            self.codes.append((chunk * bins + rank * bins // n) * 4 + cell)

    def count(self, weight: np.ndarray | None = None) -> np.ndarray:
        """Weighted customers ``(scores, chunks, bins, arm and outcome)``."""
        size = int(np.prod(self.shape))
        return np.array(
            [np.bincount(c, weights=weight, minlength=size).reshape(self.shape) for c in self.codes]
        )


def binned_curves(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Area between the gain and the random line (orders learners like Qini) and IG on ``GRID``."""
    cum = np.concatenate([np.zeros((len(counts), 1, 4)), counts.cumsum(axis=1)], axis=1)
    total = cum.sum(axis=2)
    share = total / total[:, -1:]
    out, area = [], []
    for c, s in zip(cum, share, strict=True):
        at = np.array([np.interp(GRID, s, c[:, j]) for j in range(4)])  # c0, c1, t0, t1
        treated, control = at[2] + at[3], at[0] + at[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            out.append((at[3] / treated - at[1] / control) * GRID)
            curve = np.nan_to_num(at[3] - at[1] * treated / control)
        area.append(np.mean(curve - GRID * curve[-1]))
    return np.array(area), np.array(out)


def half_split_inference(
    scores: dict[str, np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    costs: np.ndarray = COSTS,
    n_splits: int = 100,
    n_boot: int = 2000,
    boot_splits: int = 20,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Usual protocol: learner and coverage chosen on one half, evaluated on the other.

    The reported statistic is the median over ``n_splits`` splits. A bootstrap replicate resamples
    the customers once and takes the same median over ``boot_splits`` new splits of the distinct
    customers, so the interval belongs to the reported statistic and no customer is in both halves.
    Costs are shares of the average effect; gains are over the better of mailing everyone and no
    one, in units of the average effect.
    """
    names, rng = list(scores), np.random.default_rng([seed, 7919])
    tables = SplitTables(scores.values(), t, y, rng)
    chunks = tables.shape[0]
    costs = np.asarray(costs, dtype=float)

    def one_split(counts: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        order = rng.permutation(chunks)
        area, ig_sel = binned_curves(counts[:, order[: chunks // 2]].sum(axis=1))
        best = int(np.argmax(area))
        ig_ev = binned_curves(counts[best : best + 1, order[chunks // 2 :]].sum(axis=1))[1][0]
        ig_sel, ig_ev = ig_sel[best] / ig_sel[best, -1], ig_ev / ig_ev[-1]
        k = np.nanargmax(ig_sel[None, :] - costs[:, None] * GRID, axis=1)
        return best, ig_ev, economic_gain(ig_ev[k], 1.0, GRID[k], costs, "best"), GRID[k]

    counts = tables.count()
    runs = [one_split(counts) for _ in range(n_splits)]
    boot_share, boot_gain = [], []
    for _ in range(n_boot):
        counts = tables.count(bootstrap_weights(len(y), rng))
        part = [one_split(counts) for _ in range(boot_splits)]
        boot_share.append(np.nanmedian([r[1] for r in part], axis=0))
        boot_gain.append(np.median([r[2] for r in part], axis=0))
    return {
        "chosen": np.array([names[r[0]] for r in runs]),
        "share": np.array([r[1] for r in runs]),
        "gain": np.array([r[2] for r in runs]),
        "phi": np.array([r[3] for r in runs]),
        "boot_share": np.array(boot_share),
        "boot_gain": np.array(boot_gain),
    }
