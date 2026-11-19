"""Ablation: how each control changes the storm estimate, from the naive comparison to spec (1).

Controls are added one at a time: naive storm vs calm days -> day of week -> holidays -> trend
(spline for short windows, month x year FE for long ones) -> weather -> lockdown and day-of-month
FE (bank). For every step the table reports the estimate with i.i.d. OLS, HAC and within-month
permutation p-values, so both the identification part (controls) and the inference part (serial
correlation) of the design can be assessed separately.

Result: reports/results/ablation_controls.csv
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd
import statsmodels.api as sm

from geomag.config import load_config, window
from geomag.context import daily_kp, read_kp_3hourly
from geomag.datasets import (
    bank_available,
    bank_dates,
    bank_panel,
    load_short_series,
    log_count,
    m5_daily_units,
)
from geomag.inference import block_permutation_test, calendar_controls, fit_hac, spline_trend
from geomag.io import keep_previous_rows, save_table
from geomag.paths import get_paths


def dummies(values) -> np.ndarray:
    return pd.get_dummies(pd.Series(values), drop_first=True).astype(float).to_numpy()


def cumulative_steps(steps: list[tuple[str, np.ndarray]]) -> list[tuple[str, np.ndarray]]:
    """[(label, block)] -> [(label, all blocks up to and including this one)]."""
    out, blocks = [], []
    for label, block in steps:
        blocks.append(np.asarray(block, dtype=float).reshape(len(block), -1))
        out.append((label, np.column_stack(blocks)))
    return out


def run(dataset, outcome, y, storm, index, steps, maxlags, inf) -> list[dict]:
    ok = np.isfinite(y)
    y, storm, index = y[ok], storm[ok], index[ok]
    rows = []
    for k, (label, ctrl) in enumerate(steps):
        ctrl = ctrl[ok]
        hac = fit_hac(y, storm[:, None], ctrl, maxlags)
        iid = sm.OLS(y, sm.add_constant(np.column_stack([storm, ctrl]))).fit()
        _, p_perm = block_permutation_test(
            y,
            storm,
            ctrl,
            index.to_period("M"),
            n_perm=inf["n_permutations"],
            seed=inf["seed"],
        )
        rows.append(
            {
                "dataset": dataset,
                "outcome": outcome,
                "step": k,
                "controls": label,
                "beta_pct": 100 * float(hac.params[1]),
                "se_iid_pct": 100 * float(iid.bse[1]),
                "se_hac_pct": 100 * float(hac.bse[1]),
                "p_iid": float(iid.pvalues[1]),
                "p_hac": float(hac.pvalues[1]),
                "p_perm": p_perm,
                "n": len(y),
                "storm_days": int(storm.sum()),
            }
        )
    return rows


def short_window_rows(cfg: dict) -> list[dict]:
    inf = cfg["inference"]
    weather = inf["weather_controls"]
    outcomes = {"X5": ("ln_receipts", "receipts"), "Kion": ("ln_hours", "hours")}
    rows = []
    for source, frame in load_short_series(cfg).items():
        df = frame.dropna(subset=["storm", *weather])
        steps = cumulative_steps(
            [
                ("naive (storm vs calm days)", np.empty((len(df), 0))),
                ("+ day of week", dummies(df.index.dayofweek)),
                ("+ holidays", calendar_controls(df)),
                ("+ spline trend", spline_trend(len(df), inf["spline_df"][source.lower()])),
                ("+ weather = spec (1)", df[weather].to_numpy()),
            ]
        )
        name, column = outcomes[source]
        rows += run(
            source,
            name,
            np.log(df[column].to_numpy(float)),
            df.storm.to_numpy(float),
            df.index,
            steps,
            inf["hac_maxlags"][source.lower()],
            inf,
        )
    return rows


def bank_rows(cfg: dict) -> list[dict]:
    inf = cfg["inference"]
    _, series, frame = bank_panel(cfg)
    dates = bank_dates(cfg)
    start, end = window(cfg, "lockdown")
    steps = cumulative_steps(
        [
            ("naive (storm vs calm days)", np.empty((len(dates), 0))),
            ("+ day of week", dummies(dates.dayofweek)),
            ("+ holidays", calendar_controls(frame)),
            ("+ month x year FE", dummies(dates.to_period("M").astype(str))),
            ("+ weather", frame[inf["weather_controls"]].to_numpy()),
            ("+ lockdown", ((dates >= start) & (dates <= end)).astype(float)),
            ("+ day-of-month FE = spec (1)", dummies(dates.day)),
        ]
    )
    rows = []
    for name in ("all", "offline"):
        rows += run(
            "Bank",
            f"ln_tx[{name}]",
            log_count(series[name].n).to_numpy(),
            frame.storm.to_numpy(float),
            dates,
            steps,
            inf["hac_maxlags"]["bank"],
            inf,
        )
    return rows


def m5_rows(cfg: dict) -> list[dict]:
    inf = cfg["inference"]
    units = m5_daily_units()
    units = units[units["all"] > 0.2 * units["all"].median()]
    idx = units.index
    kp = daily_kp(
        read_kp_3hourly(get_paths().raw / "kp" / "Kp_ap_since_1932.txt"),
        str(idx.min().date()),
        str(idx.max().date()),
        cfg["storm"]["kp_threshold"],
        utc_offset_hours=cfg["storm"]["m5_utc_offset_hours"],
    ).reindex(idx)
    us = holidays.US(years=range(idx.year.min(), idx.year.max() + 1))
    steps = cumulative_steps(
        [
            ("naive (storm vs calm days)", np.empty((len(idx), 0))),
            ("+ day of week", dummies(idx.dayofweek)),
            ("+ holidays", np.array([int(d in us) for d in idx], dtype=float)),
            ("+ month x year FE = spec (1)", dummies(idx.to_period("M").astype(str))),
        ]
    )
    return run(
        "M5",
        "ln_units[all]",
        np.log(units["all"].to_numpy(float)),
        kp.storm.to_numpy(float),
        idx,
        steps,
        14,
        inf,
    )


def main() -> None:
    cfg = load_config()
    rows = short_window_rows(cfg) + m5_rows(cfg)
    table = pd.DataFrame(rows)
    if bank_available():
        table = pd.concat([table, pd.DataFrame(bank_rows(cfg))], ignore_index=True)
    else:
        table = keep_previous_rows(table, "ablation_controls", lambda old: old.dataset.eq("Bank"))
    save_table(table, "ablation_controls", decimals=4)
    with pd.option_context("display.width", 220):
        print(table.round(3).to_string())


if __name__ == "__main__":
    main()
