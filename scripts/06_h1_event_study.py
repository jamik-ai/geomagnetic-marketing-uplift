"""Событийное исследование (предтренды) и рандомизационный тест эффекта в день бури.

Результаты: reports/results/h1_event_study.csv, h1_perm_beta0.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from geomag.config import load_config
from geomag.datasets import load_context, load_short_series
from geomag.inference import (
    block_permutation_test,
    daily_design,
    event_study,
    holm_adjust,
)
from geomag.io import save_table

SERIES = {  # название -> (источник, столбец)
    "X5": ("X5", "receipts"),
    "X5 mean check": ("X5", "mean_check"),
    "Kion views": ("Kion", "views"),
    "Kion hours": ("Kion", "hours"),
}


def main() -> None:
    cfg = load_config()
    inf = cfg["inference"]
    weather = inf["weather_controls"]
    frames = load_short_series(cfg)
    full_storm = load_context().storm  # storms just outside the window
    events, perms = [], []
    for name, (source, column) in SERIES.items():
        key = source.lower()
        df = frames[source].dropna(subset=weather)
        y = np.log(df[column]).to_numpy()
        _, ctrl = daily_design(df, inf["spline_df"][key], weather)
        es = event_study(
            y,
            df,
            ctrl,
            tuple(inf["event_study_leads_lags"]),
            inf["hac_maxlags"][key],
            full_storm=full_storm,
        )
        events.append(es.assign(source=name))
        obs, p = block_permutation_test(
            y,
            df.storm.to_numpy(),
            ctrl,
            df.index.to_period("M"),
            lags=0,
            n_perm=inf["n_permutations"],
            seed=inf["seed"],
        )
        perms.append({"source": name, "beta0_pct": 100 * obs, "p_perm": p})
    perm_table = pd.DataFrame(perms)
    perm_table["p_holm"] = holm_adjust(perm_table.p_perm)
    event_table = pd.concat(events, ignore_index=True)[
        ["source", "k", "beta_pct", "se_pct", "joint_lead_p"]
    ]
    save_table(event_table, "h1_event_study")
    save_table(perm_table, "h1_perm_beta0", decimals=4)
    print(perm_table.round(4).to_string())
    print(event_table.groupby("source").joint_lead_p.first().round(3).to_string())


if __name__ == "__main__":
    main()
