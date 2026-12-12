"""H3: матрица «прогноз × факт» на архиве прогнозов NOAA и непрерывная спецификация.

Ячейки: F=1,S=0 (ожидание: прогноз без бури), F=0,S=1 (физиология: буря без прогноза), F=1,S=1.
Непрерывная спецификация: ln Y = ... + a S_t + b P(Kp>=4)/10 — реакция на прогноз при
зафиксированной фактической буре.

Результаты: reports/results/h3_noaa_2x2.csv, h3_noaa_continuous.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from geomag.config import load_config, window
from geomag.datasets import bank_available, bank_panel, load_forecasts, load_short_series, log_count
from geomag.forecast import forecast_series
from geomag.inference import calendar_controls, daily_design, monthly_fe_controls
from geomag.io import keep_previous_rows, save_table


def main() -> None:
    cfg = load_config()
    inf, fcfg = cfg["inference"], cfg["forecast"]
    weather = inf["weather_controls"]
    fc = load_forecasts()
    jobs = {}  # название -> (таблица, исход, тип контролей)
    if bank_available():
        _, series, bank = bank_panel(cfg)
        bank = bank.assign(p_fc=forecast_series(fc, bank.index, fcfg["horizon_days"]))
        bank["off"] = log_count(series["offline"].n)
        bank["on"] = log_count(series["online"].n)
        bank["diff"] = bank.on - bank.off
        jobs["Банк: офлайн, ln операций"] = (bank, "off", "bank")
        jobs["Банк: онлайн, ln операций"] = (bank, "on", "bank")
        jobs["Банк: онлайн − офлайн"] = (bank, "diff", "bank")
    short = load_short_series(cfg)
    for key in short:
        short[key] = short[key].assign(
            p_fc=forecast_series(fc, short[key].index, fcfg["horizon_days"])
        )
    x5, kion = short["X5"], short["Kion"]
    jobs |= {
        "X5: ln чеков": (x5.assign(y=np.log(x5.receipts)), "y", "x5"),
        "X5: ln среднего чека": (x5.assign(y=np.log(x5.mean_check)), "y", "x5"),
        "Kion: ln часов": (kion.assign(y=np.log(kion.hours)), "y", "kion"),
        "Kion: ln просмотров": (kion.assign(y=np.log(kion.views)), "y", "kion"),
    }
    rows, cont = [], []
    for name, (frame, ycol, kind) in jobs.items():
        df = frame.dropna(subset=["p_fc", "storm", *weather, ycol])
        y, storm = df[ycol].to_numpy(), df.storm.to_numpy()
        if kind == "bank":
            ctrl = monthly_fe_controls(
                df.index,
                calendar_controls(df),
                tuple(window(cfg, "lockdown")),
                df[weather].to_numpy(),
                day_of_month=inf["bank_day_of_month_fe"],
            )
        else:
            ctrl = daily_design(df, inf["spline_df"][kind], weather)[1]
        maxlags = inf["hac_maxlags"][kind]
        for thr in fcfg["sensitivity_thresholds"]:
            f = (df.p_fc.to_numpy() >= thr).astype(float)
            cells = {"f10": f * (1 - storm), "f01": (1 - f) * storm, "f11": f * storm}
            x = sm.add_constant(np.column_stack([cells["f10"], cells["f01"], cells["f11"], ctrl]))
            res = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
            additive = np.zeros(len(res.params))
            additive[3], additive[1], additive[2] = 1, -1, -1  # b11 = b10 + b01
            equal = np.zeros(len(res.params))
            equal[1], equal[2] = 1, -1  # b10 = b01
            p_add = float(res.wald_test(additive.reshape(1, -1), scalar=True).pvalue)
            p_eq = float(res.wald_test(equal.reshape(1, -1), scalar=True).pvalue)
            for j, cell in enumerate(["f10", "f01", "f11"], start=1):
                rows.append(
                    {
                        "outcome": name,
                        "thr": thr,
                        "cell": cell,
                        "beta_pct": 100 * res.params[j],
                        "se_pct": 100 * res.bse[j],
                        "days": int(cells[cell].sum()),
                        "p_additive": p_add,
                        "p_expect_eq_physio": p_eq,
                    }
                )
        x = sm.add_constant(np.column_stack([storm, df.p_fc.to_numpy() / 10, ctrl]))
        res = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
        cont.append(
            {
                "outcome": name,
                "b_storm_pct": 100 * res.params[1],
                "se_storm": 100 * res.bse[1],
                "b_pforecast_per10pp_pct": 100 * res.params[2],
                "se_pf": 100 * res.bse[2],
                "p_pf": float(res.pvalues[2]),
                "n": len(y),
            }
        )
    table, continuous = pd.DataFrame(rows), pd.DataFrame(cont)
    if not bank_available():  # банковские строки прежнего расчёта сохраняются

        def is_bank(d: pd.DataFrame) -> pd.Series:
            return d.outcome.str.startswith("Банк")

        table = keep_previous_rows(table, "h3_noaa_2x2", is_bank)
        continuous = keep_previous_rows(continuous, "h3_noaa_continuous", is_bank)
    save_table(table, "h3_noaa_2x2")
    save_table(continuous, "h3_noaa_continuous")
    print(table[table.thr == fcfg["threshold"]].round(2).to_string())
    print(continuous.round(3).to_string())


if __name__ == "__main__":
    main()
