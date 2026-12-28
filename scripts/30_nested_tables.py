"""H1-H2 on independent test customers: what targeting gives, when it pays, how sure we are.

Models are trained on 60 % of the customers, the learner and the coverage are chosen on 20 %, and
the frozen strategy is evaluated once on the last 20 %; five outer folds give every customer one
test (scripts/29_nested_scores.py). The bootstrap resamples the test customers, so its statistic is
the reported one.

Two break-even points are kept apart:

* economic: the contact cost at which the estimated gain becomes positive;
* statistical: the first cost at which the lower bound of the interval is above zero, pointwise or
  with a band that covers the whole cost curve (sup-t). It depends on the sample size.

Results: reports/results/nested_{summary,curves,cost,threshold,repeats}.csv
"""

from __future__ import annotations

import argparse
from importlib import import_module

import numpy as np
import pandas as pd

from geomag.config import load_config
from geomag.evaluate import COSTS, GRID, break_even, simultaneous_band, two_sided_p
from geomag.io import save_table
from geomag.nested import NestedEvaluation, grid_position
from geomag.uplift import LEARNERS

nested_folds = import_module("29_nested_scores").nested_folds
AT30 = grid_position(0.3)
RULES = {
    "uplift_model": "chosen",
    "response": "response",
    "likely_buyers": "likely_buyers",
    "rfm_score": "rfm_score",
    "rfm_uplift": "rfm_uplift",
    "rare_buyers": "rare_buyers",
}


def interval(draws: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def threshold_row(name: str, method: str, result: dict) -> dict:
    """Economic break-even with its interval and the statistical ones for one strategy."""
    point, boot = result["point"]["gain"], result["boot"]["gain"]
    lo_point = np.quantile(boot, 0.025, axis=0)
    lo_band, _, critical = simultaneous_band(point, boot)
    draws = np.array([break_even(COSTS, g) for g in boot])

    def cost_range(lower: np.ndarray) -> tuple[float, float]:
        positive = COSTS[lower > 0]
        return (positive.min(), positive.max()) if len(positive) else (np.nan, np.nan)

    pointwise, band = cost_range(lo_point), cost_range(lo_band)
    lo, hi = np.quantile(draws, [0.025, 0.975], method="higher")
    return {
        "dataset": name,
        "strategy": method,
        "break_even": break_even(COSTS, point),
        "break_even_lo": lo,
        "break_even_hi": hi,  # inf: no gain at a cost equal to the average effect
        "share_no_gain": np.isinf(draws).mean(),
        "pointwise_from": pointwise[0],
        "pointwise_to": pointwise[1],
        "band_from": band[0],
        "band_to": band[1],
        "band_critical": critical,
    }


def analyse(name: str, cfg: dict, n_boot: int | None = None) -> dict[str, pd.DataFrame]:
    up = cfg["uplift"]
    folds, t, y = nested_folds(name, "clean")
    ev = NestedEvaluation(folds, t, y)
    strategies = {rule: ev.strategy(method) for rule, method in RULES.items()}
    strategies |= {m: ev.strategy(m) for m in LEARNERS}
    out = ev.run(strategies, n_boot or up["nested"]["bootstrap"][name], up["seed"])
    full = out["uplift_model"]
    summary = []
    for rule, r in out.items():
        share = r["boot"]["share"][:, AT30]
        lo, hi = interval(share)
        q_lo, q_hi = interval(r["boot"]["qini"])
        d = full["boot"]["share"][:, AT30] - share
        d_lo, d_hi = interval(d) if rule != "uplift_model" else (np.nan, np.nan)
        summary.append(
            {
                "dataset": name,
                "strategy": rule,
                "chosen": "/".join(ev.chosen) if rule == "uplift_model" else rule,
                "qini": r["point"]["qini"],
                "qini_lo": q_lo,
                "qini_hi": q_hi,
                "share_at_30": r["point"]["share"][AT30],
                "share_lo": lo,
                "share_hi": hi,
                "gain_over_random_p": two_sided_p(share - 0.3),
                "model_minus_rule": full["point"]["share"][AT30] - r["point"]["share"][AT30],
                "diff_lo": d_lo,
                "diff_hi": d_hi,
                "seconds": np.mean([f[f"seconds/{m}"] for f, m in _methods(ev, rule)]),
            }
        )
    share = full["boot"]["share"]
    band = simultaneous_band(full["point"]["share"][4:], share[:, 4:])  # small coverage is noise
    pad = np.full(4, np.nan)
    curves = pd.DataFrame(
        {
            "dataset": name,
            "phi": GRID,
            "ig_over_ate": full["point"]["share"],
            "ci_lo": np.nanquantile(share, 0.025, axis=0),
            "ci_hi": np.nanquantile(share, 0.975, axis=0),
            "band_lo": np.r_[pad, band[0]],
            "band_hi": np.r_[pad, band[1]],
        }
    )
    gain = full["boot"]["gain"]
    band_lo, band_hi, _ = simultaneous_band(full["point"]["gain"], gain)
    cost = pd.DataFrame(
        {
            "dataset": name,
            "c_over_ate": COSTS,
            "phi": strategies["uplift_model"].phi,
            "gain": full["point"]["gain"],
            "ci_lo": np.quantile(gain, 0.025, axis=0),
            "ci_hi": np.quantile(gain, 0.975, axis=0),
            "band_lo": band_lo,
            "band_hi": band_hi,
        }
    )
    threshold = pd.DataFrame(
        [threshold_row(name, m, out[m]) for m in ("uplift_model", *LEARNERS, "rfm_uplift")]
    )
    return {
        "summary": pd.DataFrame(summary),
        "curves": curves,
        "cost": cost,
        "threshold": threshold,
    }


def _methods(ev: NestedEvaluation, rule: str) -> list[tuple[dict, str]]:
    """Fold and method whose training time counts: the full protocol trains all six learners."""
    if rule == "uplift_model":
        return [(f, m) for f in ev.folds for m in LEARNERS]
    return [(f, RULES.get(rule, rule)) for f in ev.folds]


def repeats(cfg: dict) -> pd.DataFrame:
    """Other random divisions into train, validation and test: new models every time."""
    rows = []
    for name, times in cfg["uplift"]["nested"]["repeats"].items():
        for seed in range(times):
            folds, t, y = nested_folds(name, "clean", seed)
            ev = NestedEvaluation(folds, t, y)
            point = ev.run({"uplift_model": ev.strategy()}, 0)["uplift_model"]["point"]
            gain = point["gain"]
            rows.append(
                {
                    "dataset": name,
                    "seed": seed,
                    "chosen": "/".join(ev.chosen),
                    "qini": point["qini"],
                    "share_at_30": point["share"][AT30],
                    "break_even": break_even(COSTS, gain),
                    **{f"gain_at_{c}": gain[np.argmin(np.abs(COSTS - c))] for c in (0.5, 0.8, 1.0)},
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("x5", "lenta", "repeats"), help="print one part only")
    parser.add_argument("--boot", type=int, help="fewer bootstrap replicates for a quick look")
    args = parser.parse_args()
    cfg = load_config()
    if args.part == "repeats":
        print(repeats(cfg).round(4).to_string())
        return
    names = [args.part] if args.part else ["x5", "lenta"]
    parts = [analyse(name, cfg, args.boot) for name in names]
    tables = {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in parts[0]}
    if not (args.part or args.boot):
        tables["repeats"] = repeats(cfg)
        for key, table in tables.items():
            save_table(table, f"nested_{key}", decimals=5)
    with pd.option_context("display.width", 220):
        for table in tables.values():
            print(table.round(4).iloc[:: 5 if len(table) > 60 else 1].to_string())


if __name__ == "__main__":
    main()
