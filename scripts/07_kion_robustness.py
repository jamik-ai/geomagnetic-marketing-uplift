"""Проверки устойчивости эффекта Kion: обрезка длительностей, тренд, порог G1, период, плацебо.

Результат: reports/results/kion_robust.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomag.config import load_config
from geomag.datasets import load_context, load_short_series
from geomag.inference import block_permutation_test, daily_design, fit_hac
from geomag.io import save_table


def main() -> None:
    cfg = load_config()
    inf = cfg["inference"]
    weather = inf["weather_controls"]
    base_df = inf["spline_df"]["kion"]
    maxlags = inf["hac_maxlags"]["kion"]
    kion = load_short_series(cfg)["Kion"]
    full_storm = load_context().storm  # для плацебо нужен ряд бурь за все годы
    rows: list[dict] = []

    def run(label, y, frame, spline_df, extra=tuple(weather), storm="storm") -> None:
        s, ctrl = daily_design(frame, spline_df, extra, storm=storm)
        res = fit_hac(y, s, ctrl, maxlags)
        obs, p = block_permutation_test(
            y,
            frame[storm].to_numpy(),
            ctrl,
            frame.index.to_period("M"),
            lags=0,
            n_perm=inf["n_permutations"],
            seed=inf["seed"],
        )
        rows.append(
            {
                "spec": label,
                "beta_pct": 100 * obs,
                "se_pct": 100 * res.bse[1],
                "p_perm": p,
                "n": len(y),
                "storm_days": int(frame[storm].sum()),
            }
        )

    df = kion
    run("ln hours (raw), baseline", np.log(df.hours).to_numpy(), df, base_df)
    run(
        "ln hours (raw), storm days in UTC",
        np.log(df.hours).to_numpy(),
        df,
        base_df,
        storm="storm_utc",
    )
    run("ln hours, durations winsorised at p99", np.log(df.hours_w).to_numpy(), df, base_df)
    run("ln median duration per view", np.log(df.med_dur).to_numpy(), df, base_df)
    run("mean watched_pct / its mean", (df.mean_pct / df.mean_pct.mean()).to_numpy(), df, base_df)
    for spline_df in (6, 20):
        run(f"ln hours w, trend df={spline_df}", np.log(df.hours_w).to_numpy(), df, spline_df)
    run("ln hours w, Kp>=5 (G1)", np.log(df.hours_w).to_numpy(), df, base_df, storm="storm_g1")
    run("ln hours w, no weather", np.log(df.hours_w).to_numpy(), df, base_df, extra=())
    sub = df.iloc[14:]
    run("ln hours w, drop first 14 days", np.log(sub.hours_w).to_numpy(), sub, base_df)
    for shift in inf[
        "placebo_shifts_days"
    ]:  # ряд бурь, сдвинутый на ~год: сезон сохранён, сроки сломаны
        placebo = df.assign(storm_pl=full_storm.shift(shift).reindex(df.index)).dropna(
            subset=["storm_pl"]
        )
        run(
            f"PLACEBO storm shifted {shift}d",
            np.log(placebo.hours_w).to_numpy(),
            placebo,
            base_df,
            storm="storm_pl",
        )
    table = pd.DataFrame(rows)
    save_table(table, "kion_robust", decimals=4)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
