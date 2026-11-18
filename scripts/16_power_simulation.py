"""Симуляция мощности: эмпирический MDE и фактический размер HAC- и перестановочного тестов.

Реальный календарь бурь и контроли сохраняются, исход генерируется как delta·S + AR(1)-шум с
параметрами, оценёнными по остаткам реальных регрессий (см. geomag/power.py).

Результаты: reports/results/power_curves.csv, power_summary.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomag.config import load_config, window
from geomag.datasets import bank_available, bank_panel, load_short_series, log_count
from geomag.inference import (
    block_permutation_distribution,
    calendar_controls,
    daily_design,
    monthly_fe_controls,
)
from geomag.io import keep_previous_rows, save_table
from geomag.power import estimate_noise, mde, monte_carlo_null, monte_carlo_p, simulate_power


def main() -> None:
    cfg = load_config()
    inf, pw = cfg["inference"], cfg["power"]
    weather = inf["weather_controls"]
    effects = [e / 100 for e in pw["effects_pct"]]
    cases = []  # (источник, исход, y, storm, ctrl, блоки, maxlags)

    for source, frame in load_short_series(cfg).items():
        key = source.lower()
        df = frame.dropna(subset=["storm", *weather])
        columns = {
            "X5": {"ln чеков": "receipts", "ln среднего чека": "mean_check"},
            "Kion": {"ln просмотров": "views", "ln часов просмотра": "hours"},
        }[source]
        ctrl = daily_design(df, inf["spline_df"][key], weather)[1]
        for label, column in columns.items():
            cases.append(
                (
                    source,
                    label,
                    np.log(df[column]).to_numpy(),
                    df.storm.to_numpy(float),
                    ctrl,
                    df.index.to_period("M"),
                    inf["hac_maxlags"][key],
                )
            )

    if bank_available():
        _, series, frame = bank_panel(cfg)
        ctrl = monthly_fe_controls(
            frame.index,
            calendar_controls(frame),
            tuple(window(cfg, "lockdown")),
            frame[weather].to_numpy(),
            day_of_month=inf["bank_day_of_month_fe"],
        )
        off, on = log_count(series["offline"].n), log_count(series["online"].n)
        bank_y = {
            "ln операций, все": log_count(series["all"].n),
            "ln операций, офлайн": off,
            "ln операций, онлайн": on,
            "онлайн − офлайн": on - off,
        }
        for label, y in bank_y.items():
            cases.append(
                (
                    "Банк",
                    label,
                    y.to_numpy(),
                    frame.storm.to_numpy(float),
                    ctrl,
                    frame.index.to_period("M"),
                    inf["hac_maxlags"]["bank"],
                )
            )

    curves, summary = [], []
    for source, label, y, storm, ctrl, blocks, maxlags in cases:
        noise = estimate_noise(y, storm, ctrl, maxlags)
        curve = simulate_power(
            storm,
            ctrl,
            blocks,
            noise,
            effects,
            maxlags,
            n_rep=pw["n_replications"],
            n_perm=pw["n_permutations"],
            alpha=pw["alpha"],
            seed=inf["seed"],
        )
        curves.append(curve.assign(source=source, outcome=label))
        _, stats = block_permutation_distribution(
            y, storm, ctrl, blocks, 0, inf["n_permutations"], inf["seed"]
        )
        size = curve[curve.effect_pct == 0].iloc[0]
        null = monte_carlo_null(storm, ctrl, noise, n_rep=pw["n_monte_carlo"], seed=inf["seed"])
        summary.append(
            {
                "source": source,
                "outcome": label,
                "n": len(y),
                "storm_days": int(storm.sum()),
                "sigma": noise.sigma,
                "rho": noise.rho,
                "hac_se_pct": 100 * noise.se_real,
                "perm_sd_pct": 100 * float(np.std(stats)),
                "mc_sd_pct": 100 * float(np.std(null)),
                "beta_pct": 100 * noise.beta_real,
                "p_mc": monte_carlo_p(noise.beta_real, null),
                "mde_rule_hac_pct": 100 * 2.8 * noise.se_real,
                "mde_rule_perm_pct": 100 * 2.8 * float(np.std(stats)),
                "mde80_hac_pct": mde(curve.effect_pct, curve.power_hac),
                "mde80_perm_pct": mde(curve.effect_pct, curve.power_perm),
                "size_hac": size.power_hac,
                "size_perm": size.power_perm,
            }
        )
        print(
            f"{source:5s} {label:22s} sigma={noise.sigma:.3f} rho={noise.rho:+.2f} "
            f"size(HAC/perm)={size.power_hac:.3f}/{size.power_perm:.3f}  "
            f"MDE80 hac={summary[-1]['mde80_hac_pct']:.1f}% "
            f"perm={summary[-1]['mde80_perm_pct']:.1f}%"
        )
    curves_table = pd.concat(curves, ignore_index=True)[
        ["source", "outcome", "effect_pct", "power_hac", "power_perm"]
    ]
    summary_table = pd.DataFrame(summary)
    if not bank_available():  # банковские строки прежнего расчёта сохраняются

        def is_bank(d: pd.DataFrame) -> pd.Series:
            return d.source == "Банк"

        curves_table = keep_previous_rows(curves_table, "power_curves", is_bank)
        summary_table = keep_previous_rows(summary_table, "power_summary", is_bank)
    save_table(curves_table, "power_curves", decimals=4)
    save_table(summary_table, "power_summary", decimals=4)


if __name__ == "__main__":
    main()
