"""Банк (2018-01-01 … 2022-08-15): H1 (уровень), H2 (онлайн − офлайн) и MCC-таблица.

H2 оценивается как регрессия разности логарифмов онлайн- и офлайн-рядов на S_t с теми же
контролями; это эквивалентно дифференциальной спецификации с дневными фиксированными эффектами
и полным взаимодействием контролей с индикатором онлайн-канала.

Результаты: reports/results/bank_h1_h2.csv, bank_placebo.csv, bank_mcc_table.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from geomag.channels import get_channels
from geomag.config import load_config, window
from geomag.datasets import bank_dates, bank_panel, load_storm_history, log_count
from geomag.inference import (
    block_permutation_test,
    calendar_controls,
    calendar_placebo,
    cumulative_effect,
    fit_hac,
    lag_matrix,
    monthly_fe_controls,
)
from geomag.io import save_table
from geomag.prepare import channel_series


def main() -> None:
    cfg = load_config()
    inf = cfg["inference"]
    weather = inf["weather_controls"]
    maxlags = inf["hac_maxlags"]["bank"]
    channels = get_channels(cfg)
    daily_mcc, series, frame = bank_panel(cfg)
    dates = bank_dates(cfg)
    ctrl = monthly_fe_controls(
        dates,
        calendar_controls(frame),
        tuple(window(cfg, "lockdown")),
        frame[weather].to_numpy(),
        day_of_month=inf["bank_day_of_month_fe"],
    )
    ctrl_no_dom = monthly_fe_controls(
        dates, calendar_controls(frame), tuple(window(cfg, "lockdown")), frame[weather].to_numpy()
    )
    blocks = dates.to_period("M")
    storm = frame.storm.to_numpy(dtype=float)
    rows: list[dict] = []

    def add(
        label: str, y: np.ndarray, s: np.ndarray = storm, lags: int = 0, ctrl: np.ndarray = ctrl
    ) -> None:
        res = fit_hac(y, lag_matrix(s, lags), ctrl, maxlags)
        cum, cum_se = cumulative_effect(res, lags)
        _, p = block_permutation_test(
            y, s, ctrl, blocks, lags=lags, n_perm=inf["n_permutations"], seed=inf["seed"]
        )
        rows.append(
            {
                "outcome": label,
                "lags": lags,
                "beta_pct": 100 * cum,
                "se_pct": 100 * cum_se,
                "p_hac": float(res.pvalues[1]) if lags == 0 else np.nan,
                "p_perm": p,
                "n": len(y),
                "storm_days": int(s.sum()),
            }
        )

    for name, s in series.items():
        add(f"ln_tx[{name}]", log_count(s.n).to_numpy())
        add(f"ln_tx[{name}]", log_count(s.n).to_numpy(), lags=inf["distributed_lags"])
        add(f"ln_ticket[{name}]", np.log(s.ticket).to_numpy())

    online, offline = series["online"], series["offline"]
    diff_n = (log_count(online.n) - log_count(offline.n)).to_numpy()
    diff_t = (np.log(online.ticket) - np.log(offline.ticket)).to_numpy()
    add("H2 diff: ln_tx[online]-ln_tx[offline]", diff_n)
    add("H2 diff: ln_tx[online]-ln_tx[offline]", diff_n, lags=inf["distributed_lags"])
    add("H2 diff: ln_ticket[online]-ln_ticket[offline]", diff_t)
    add("online share (pp)", (online.n / (online.n + offline.n)).to_numpy())

    # устойчивость: без 4814 (связь), порог G1, плацебо-сдвиги ряда бурь
    online_robust = channel_series(daily_mcc, channels.online_robust, dates)
    add("ln_tx[online excl. 4814 telecom]", log_count(online_robust.n).to_numpy())
    add("H2 diff excl. 4814", (log_count(online_robust.n) - log_count(offline.n)).to_numpy())
    # без эффектов числа месяца (спецификация первой версии работы)
    add("NO DAY-OF-MONTH FE: ln_tx[all]", log_count(series["all"].n).to_numpy(), ctrl=ctrl_no_dom)
    add("NO DAY-OF-MONTH FE: ln_tx[offline]", log_count(offline.n).to_numpy(), ctrl=ctrl_no_dom)
    add("NO DAY-OF-MONTH FE: H2 diff", diff_n, ctrl=ctrl_no_dom)
    g1 = frame.storm_g1.to_numpy(dtype=float)
    add("ln_tx[offline], Kp>=5 (G1)", log_count(offline.n).to_numpy(), s=g1)
    add("ln_tx[online], Kp>=5 (G1)", log_count(online.n).to_numpy(), s=g1)
    history = load_storm_history(cfg)  # для сдвигов за пределы окна нужны реальные бури до 2018 г.
    for shift in inf["placebo_shifts_days"]:
        placebo = history.shift(shift).reindex(dates).to_numpy(dtype=float)
        add(
            f"PLACEBO storm shifted {shift}d: ln_tx[offline]",
            log_count(offline.n).to_numpy(),
            s=placebo,
        )
        add(f"PLACEBO storm shifted {shift}d: H2 diff", diff_n, s=placebo)
    table = pd.DataFrame(rows)
    save_table(table, "bank_h1_h2")
    with pd.option_context("display.width", 220):
        print(table.round(3).to_string())

    # распределение оценок для всех сдвигов календаря бурь, а не для трёх почти одинаковых
    first, last = inf["calendar_placebo_shifts"]
    shifts = np.arange(first, last + 1)
    day = shifts % 365.25
    same_season = np.minimum(day, 365.25 - day) <= 10
    placebo_rows = []
    for label, y in (
        ("ln_tx[all]", log_count(series["all"].n).to_numpy()),
        ("ln_tx[offline]", log_count(offline.n).to_numpy()),
        ("ln_tx[online]", log_count(online.n).to_numpy()),
        ("H2 diff", diff_n),
    ):
        obs = fit_hac(y, storm[:, None], ctrl, maxlags).params[1]
        draws = calendar_placebo(y, history, dates, ctrl, shifts)
        for sample, d in (("all shifts", draws), ("same season", draws[same_season])):
            placebo_rows.append(
                {
                    "outcome": label,
                    "sample": sample,
                    "n_calendars": len(d),
                    "beta_pct": 100 * obs,
                    "placebo_mean_pct": 100 * d.mean(),
                    "placebo_sd_pct": 100 * d.std(),
                    "p_placebo": (1 + np.sum(np.abs(d) >= abs(obs))) / (len(d) + 1),
                }
            )
    placebo_table = pd.DataFrame(placebo_rows)
    save_table(placebo_table, "bank_placebo")
    print(placebo_table.round(3).to_string())

    # MCC-уровень: отдельная регрессия по каждой категории, FDR по Бенджамини–Хохбергу
    totals = daily_mcc.groupby("mcc").n.sum()
    out = []
    for mcc in totals[totals >= inf["mcc_min_transactions"]].index:
        y = np.log(
            daily_mcc[daily_mcc.mcc == mcc].set_index("date").n.reindex(dates).replace(0, np.nan)
        ).to_numpy()
        ok = ~np.isnan(y)
        if ok.sum() < 1000:
            continue
        x = sm.add_constant(np.column_stack([storm, ctrl]))[ok]
        res = sm.OLS(y[ok], x).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
        out.append(
            {
                "mcc": mcc,
                "n_total": int(totals[mcc]),
                "beta_pct": 100 * res.params[1],
                "se_pct": 100 * res.bse[1],
                "p": float(res.pvalues[1]),
                "channel": channels.label(mcc),
            }
        )
    mcc_table = pd.DataFrame(out)
    mcc_table["q_bh"] = multipletests(mcc_table.p, method="fdr_bh")[1]
    mcc_table["sig_q05"] = mcc_table.q_bh < 0.05
    mcc_table = mcc_table.sort_values("p")
    save_table(mcc_table, "bank_mcc_table", decimals=4)
    print(f"MCC: {len(mcc_table)}, значимых при q<0.05: {int(mcc_table.sig_q05.sum())}")
    print(mcc_table.head(10).round(3).to_string())


if __name__ == "__main__":
    main()
