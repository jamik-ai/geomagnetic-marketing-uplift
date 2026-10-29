"""H1 на суточных рядах X5 и Kion: эффект бури при контроле календаря, тренда и погоды.

Спецификация (1): ln Y_t = a + sum_j b_j S_{t-j} + календарь + сплайн-тренд [+ погода].
Накопленный эффект S_t ... S_{t-3} проверяется рандомизационным тестом (перестановки внутри месяца).

Результат: reports/results/h1_series.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomag.config import load_config
from geomag.datasets import load_short_series
from geomag.inference import (
    block_permutation_test,
    cumulative_effect,
    daily_design,
    fit_hac,
)
from geomag.io import save_table

OUTCOMES = {
    "X5": {"ln_receipts": "receipts", "ln_mean_check": "mean_check", "ln_clients": "clients"},
    "Kion": {"ln_views": "views", "ln_hours": "hours", "ln_users": "users"},
}
SPECS = {"(1) calendar+trend": False, "(2) +weather": True}


def main() -> None:
    cfg = load_config()
    inf = cfg["inference"]
    weather = inf["weather_controls"]
    lags_cum = inf["distributed_lags"]
    rows = []
    for source, frame in load_short_series(cfg).items():
        spline_df = inf["spline_df"][source.lower()]
        maxlags = inf["hac_maxlags"][source.lower()]
        df = frame.dropna(subset=["storm", *weather])
        for outcome, column in OUTCOMES[source].items():
            y = np.log(df[column]).to_numpy()
            for spec, use_weather in SPECS.items():
                for lags in (0, lags_cum):
                    s, ctrl = daily_design(df, spline_df, weather if use_weather else (), lags=lags)
                    res = fit_hac(y, s, ctrl, maxlags)
                    cum, cum_se = cumulative_effect(res, lags)
                    row = {
                        "source": source,
                        "outcome": outcome,
                        "spec": spec,
                        "lags": lags,
                        "n": len(y),
                        "storm_days": int(df.storm.sum()),
                        "b0_pct": 100 * res.params[1],
                        "b0_se": 100 * res.bse[1],
                        "cum_pct": 100 * cum,
                        "cum_se": 100 * cum_se,
                    }
                    if use_weather and lags == lags_cum:
                        _, row["p_perm"] = block_permutation_test(
                            y,
                            df.storm.to_numpy(),
                            ctrl,
                            df.index.to_period("M"),
                            lags=lags,
                            n_perm=inf["n_permutations"],
                            seed=inf["seed"],
                        )
                    rows.append(row)
    table = pd.DataFrame(rows)
    save_table(table, "h1_series")
    with pd.option_context("display.width", 200):
        print(table.round(2).to_string())


if __name__ == "__main__":
    main()
