"""H3, механизм: внимание к бурям (просмотры русской Википедии) и модерация эффекта ожидания.

Внимание — логарифм суточных просмотров статьи «Геомагнитная буря» при контроле эффектов
«месяц × год», дня недели и праздников; плацебо — статья «Солнечная вспышка».

Просмотры Википедии и прогнозы NOAA публикуются за сутки UTC, поэтому геомагнитная активность здесь
тоже берётся за сутки UTC; остальные варианты выравнивания — в attention_timezones.csv. Связь не
каузальная: новости и соцсети реагируют на те же события, что и прогноз.

Проверки устойчивости реакции на прогноз: вчерашняя и завтрашняя буря, сила бури (Kp max),
только спокойные дни. Модерация требует банковских данных.

Результаты: reports/results/attention_{response,timezones,placebo}.csv, h3_attention_moderation.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from geomag.config import load_config, window
from geomag.context import daily_kp, read_kp_3hourly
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
from geomag.paths import get_paths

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


def kp_history(cfg: dict, index: pd.DatetimeIndex, offset: int) -> pd.DataFrame:
    """Kp maximum, active-day flag and their lags for days that start at ``UTC - offset`` hours."""
    kp3 = read_kp_3hourly(get_paths().raw / "kp" / "Kp_ap_since_1932.txt")
    pad = pd.Timedelta(days=5)
    days = daily_kp(
        kp3,
        str((index.min() - pad).date()),
        str((index.max() + pad).date()),
        cfg["storm"]["kp_threshold"],
        utc_offset_hours=offset,
    )
    return pd.DataFrame(
        {
            "storm": days.storm,
            "storm_lag1": days.storm.shift(1),
            "storm_lead1": days.storm.shift(-1),
            "kp_max": days.kp_max,
            **{f"kp_lag{j}": days.kp_max.shift(j) for j in (1, 2, 3)},
        }
    ).reindex(index)


def coefficient(y: np.ndarray, frame: pd.DataFrame, base: np.ndarray) -> tuple[float, float, int]:
    """Forecast coefficient (per 10 pp), its HAC error and the number of days, baseline spec."""
    ok = (frame[["p_fc", "storm"]].notna().all(axis=1) & np.isfinite(y)).to_numpy()
    x = np.column_stack([frame.p_fc[ok] / 10, frame.storm[ok].to_numpy(float)])
    fit = fit_hac(y[ok], x, base[ok], 7)
    return float(fit.params[1]), float(fit.bse[1]), int(ok.sum())


def shift_days(series: pd.Series, share: float) -> pd.Series:
    """Daily series of days that start earlier: ``share`` of the day belongs to the day before."""
    return share * series.shift(1) + (1 - share) * series


def attention_timezones(cfg, dates, forecast, views, base) -> pd.DataFrame:
    """The baseline specification under different alignments of the daily series.

    Views and forecasts exist only for UTC days. "All in Moscow time" approximates them by
    weighting two UTC days (three hours of the previous one).
    """
    offset = cfg["storm"]["utc_offset_hours"]
    specs = {
        "все ряды по суткам UTC": (0, False),
        "активность по Москве, просмотры и прогноз UTC": (offset, False),
        "все ряды по Москве (приближённо)": (offset, True),
        "окно активности сдвинуто на -3 ч": (-3, False),
    }
    rows = []
    for name, (kp_offset, moscow) in specs.items():
        frame = kp_history(cfg, dates, kp_offset)
        frame["p_fc"] = shift_days(forecast, offset / 24) if moscow else forecast
        for article in cfg["wikipedia"]["articles"]:
            v = shift_days(views[article], offset / 24) if moscow else views[article]
            b, se, n = coefficient(np.log(v.reindex(dates).to_numpy(float)), frame, base)
            rows.append(
                {
                    "spec": name,
                    "kp_offset_hours": kp_offset,
                    "article": article.replace("_", " "),
                    "n": n,
                    "b_forecast_per10": b,
                    "se_forecast": se,
                    "forecast_pct": 100 * np.expm1(b),
                    "pct_lo": 100 * np.expm1(b - 1.96 * se),
                    "pct_hi": 100 * np.expm1(b + 1.96 * se),
                }
            )
    return pd.DataFrame(rows)


def attention_placebo(cfg, frame, views, base) -> pd.DataFrame:
    """Every placebo article and the direct test of its difference from the main article.

    The difference of coefficients is the coefficient in the regression of the log ratio of views,
    so its error accounts for the correlation of the two series.
    """
    wiki = cfg["wikipedia"]
    log_views = np.log(views.where(views > 0))
    main = log_views[wiki["articles"][0]].to_numpy()
    series = {a: ("плацебо", log_views[a]) for a in [wiki["articles"][1], *wiki["topic_placebos"]]}
    series["Контрольная группа (среднее)"] = ("контроль", log_views[wiki["controls"]].mean(axis=1))
    series |= {a: ("контроль: статья", log_views[a]) for a in wiki["controls"]}
    rows = []
    for name, (kind, values) in {wiki["articles"][0]: ("основная", None), **series}.items():
        y = main if values is None else values.to_numpy()
        b, se, n = coefficient(y, frame, base)
        d, d_se, _ = (np.nan, np.nan, 0) if values is None else coefficient(main - y, frame, base)
        rows.append(
            {
                "kind": kind,
                "article": name.replace("_", " "),
                "median_views": np.nan if name not in views else views[name].median(),
                "n": n,
                "b_forecast_per10": b,
                "se_forecast": se,
                "forecast_pct": 100 * np.expm1(b),
                "diff_from_main": d,
                "diff_se": d_se,
                "diff_z": d / d_se,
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
    forecast = forecast_series(load_forecasts(), ctx.index, fcfg["horizon_days"])
    views = load_wikipedia()
    calendar = ctx.assign(p_fc=forecast).join(views[articles]).reindex(dates)
    base = monthly_fe_controls(dates, calendar_controls(calendar))  # без локдауна и погоды
    utc = kp_history(cfg, dates, 0)
    frame = utc.join(calendar[["p_fc", *articles]])
    tables = {
        "attention_response": attention_response(frame, base, articles),
        "attention_timezones": attention_timezones(
            cfg, dates, forecast.reindex(dates), views, base
        ),
        "attention_placebo": attention_placebo(cfg, frame, views.reindex(dates), base),
    }
    for name, table in tables.items():
        save_table(table, name)
        with pd.option_context("display.width", 200):
            print(table.round(3).to_string())
    frame = calendar  # расходы банка — по московским суткам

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
