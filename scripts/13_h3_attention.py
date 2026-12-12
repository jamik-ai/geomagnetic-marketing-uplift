"""H3, механизм: внимание к бурям (просмотры русской Википедии) и модерация эффекта ожидания.

Внимание — логарифм суточных просмотров статьи «Геомагнитная буря» при контроле эффектов
«месяц × год», дня недели и праздников; плацебо — статья «Солнечная вспышка».

Проверки устойчивости реакции на прогноз: вчерашняя и завтрашняя буря, сила бури (Kp max),
только спокойные дни. Модерация требует банковских данных.

Результаты: reports/results/attention_response.csv, h3_attention_moderation.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from geomag.config import load_config, window
from geomag.datasets import (
    bank_available,
    bank_dates,
    bank_panel,
    load_context,
    load_forecasts,
    load_wikipedia,
    log_count,
)
from geomag.forecast import forecast_series
from geomag.inference import calendar_controls, fit_hac, monthly_fe_controls
from geomag.io import save_table

# спецификация -> регрессоры помимо прогноза
KP_HISTORY = ["kp_max", "kp_lag1", "kp_lag2", "kp_lag3"]
ATTENTION_SPECS = {
    "базовая: буря + прогноз": ["storm"],
    "+ буря вчера": ["storm", "storm_lag1"],
    "+ буря вчера и завтра": ["storm", "storm_lag1", "storm_lead1"],
    "+ сила: Kp max за сегодня и 3 прошлых дня, буря завтра": [*KP_HISTORY, "storm_lead1"],
    "только спокойные дни (нет бури сегодня и вчера)": ["storm_lead1"],
}


def attention_response(frame: pd.DataFrame, base: np.ndarray, articles: list[str]) -> pd.DataFrame:
    """Реакция внимания на бурю и прогноз; проверки на вчерашнюю бурю, силу бури и спокойные дни.

    Прогноз NOAA во многом повторяет вчерашнюю обстановку (персистентность), поэтому реакцию на
    прогноз нужно отделить от запаздывающей реакции на уже прошедшую бурю. Календарные контроли
    ``base`` входят в ту же регрессию: если очистить от них только просмотры, но не прогноз,
    коэффициент смещается к нулю.
    """
    labels = {articles[0]: "Геомагнитная буря", articles[1]: "Солнечная вспышка (плацебо-статья)"}
    ok = frame[["p_fc", *KP_HISTORY, "storm_lag1", "storm_lead1"]].notna().all(axis=1)
    rows = []
    for spec, regressors in ATTENTION_SPECS.items():
        keep = ok & (frame.storm == 0) & (frame.storm_lag1 == 0) if "спокойные" in spec else ok
        sub = frame[keep]
        x = np.column_stack([sub.p_fc / 10, sub[regressors].to_numpy(float)])
        for article in articles:
            fit = fit_hac(np.log(sub[article].to_numpy(float)), x, base[keep.to_numpy()], 7)
            storm = 1 + 1 + regressors.index("storm") if "storm" in regressors else None
            rows.append(
                {
                    "spec": spec,
                    "article": labels[article],
                    "n": len(sub),
                    "b_storm": fit.params[storm] if storm else np.nan,
                    "se_storm": fit.bse[storm] if storm else np.nan,
                    "b_forecast_per10": fit.params[1],
                    "se_forecast": fit.bse[1],
                    "forecast_pct": 100 * np.expm1(fit.params[1]),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    inf, fcfg = cfg["inference"], cfg["forecast"]
    weather = inf["weather_controls"]
    articles = cfg["wikipedia"]["articles"]
    dates = pd.date_range(*window(cfg, "attention"))
    ctx = load_context()
    ctx = ctx.assign(
        storm_lag1=ctx.storm.shift(1),
        storm_lead1=ctx.storm.shift(-1),
        **{f"kp_lag{j}": ctx.kp_max.shift(j) for j in (1, 2, 3)},
        p_fc=forecast_series(load_forecasts(), ctx.index, fcfg["horizon_days"]),
    )
    frame = ctx.join(load_wikipedia()[articles]).reindex(dates)
    base = monthly_fe_controls(dates, calendar_controls(frame))  # без локдауна и погоды
    response = attention_response(frame, base, articles)
    save_table(response, "attention_response")
    with pd.option_context("display.width", 200):
        print(response.round(3).to_string())

    if not bank_available():
        print("банковских данных нет: модерация по вниманию не пересчитана")
        return
    _, series, _ = bank_panel(cfg)
    # внимание дня — остаток ln(просмотров) после календарных контролей
    views = np.log(frame[articles[0]].to_numpy(float))
    frame["A"] = sm.OLS(views, sm.add_constant(base)).fit().resid
    dates = bank_dates(cfg)
    frame = frame.reindex(dates)
    # модерация: эффект «ожидания» (прогноз без бури) в верхней трети внимания против остальных
    ctrl = monthly_fe_controls(
        dates,
        calendar_controls(frame),
        tuple(cfg["windows"]["lockdown"]),
        frame[weather].to_numpy(),
        day_of_month=inf["bank_day_of_month_fe"],
    )
    d = frame.assign(off=log_count(series["offline"].n), on=log_count(series["online"].n))
    d["diff"] = d.on - d.off
    keep = d.dropna(subset=["p_fc", "A", "off", "temp"]).index
    d = d.loc[keep]
    ctrl_d = ctrl[[dates.get_loc(i) for i in keep]]
    high = (d.A.quantile(fcfg["attention_quantile"]) <= d.A).astype(float).to_numpy()
    f = (d.p_fc.to_numpy() >= fcfg["threshold"]).astype(float)
    s = d.storm.to_numpy()
    rows = []
    for outcome in ("off", "on", "diff"):
        x = sm.add_constant(
            np.column_stack(
                [f * (1 - s) * high, f * (1 - s) * (1 - high), (1 - f) * s, f * s, high, ctrl_d]
            )
        )
        res = sm.OLS(d[outcome].to_numpy(), x).fit(
            cov_type="HAC", cov_kwds={"maxlags": inf["hac_maxlags"]["bank"]}
        )
        restr = np.zeros(len(res.params))
        restr[1], restr[2] = 1, -1
        rows.append(
            {
                "outcome": outcome,
                "expect_highattn": 100 * res.params[1],
                "se_hi": 100 * res.bse[1],
                "expect_lowattn": 100 * res.params[2],
                "se_lo": 100 * res.bse[2],
                "physio": 100 * res.params[3],
                "se_phys": 100 * res.bse[3],
                "p_hi_eq_lo": float(res.wald_test(restr.reshape(1, -1), scalar=True).pvalue),
                "days_hi": int((f * (1 - s) * high).sum()),
                "days_lo": int((f * (1 - s) * (1 - high)).sum()),
            }
        )
    moderation = pd.DataFrame(rows)
    save_table(moderation, "h3_attention_moderation")
    print(moderation.round(3).to_string())


if __name__ == "__main__":
    main()
