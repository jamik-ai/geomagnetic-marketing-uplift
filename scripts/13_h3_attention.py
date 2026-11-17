"""H3, механизм: внимание к бурям (просмотры русской Википедии) и модерация эффекта ожидания.

Внимание — остаток логарифма суточных просмотров статьи «Геомагнитная буря» после вычитания
эффектов «месяц × год», дня недели и праздников; плацебо — статья «Солнечная вспышка».

Результаты: reports/results/attention_response.csv, h3_attention_moderation.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from geomag.config import load_config
from geomag.datasets import bank_panel, load_forecasts, load_wikipedia, log_count
from geomag.forecast import forecast_series
from geomag.inference import calendar_controls, monthly_fe_controls
from geomag.io import save_table


def main() -> None:
    cfg = load_config()
    inf, fcfg = cfg["inference"], cfg["forecast"]
    weather = inf["weather_controls"]
    articles = cfg["wikipedia"]["articles"]
    _, series, frame = bank_panel(cfg)
    dates = frame.index
    frame = frame.assign(pa1=forecast_series(load_forecasts(), dates, fcfg["horizon_days"]))
    frame = frame.join(load_wikipedia()[articles])
    base = monthly_fe_controls(dates, calendar_controls(frame))  # без локдауна и погоды

    def attention(views: pd.Series) -> pd.Series:
        """Остаток ln(просмотров) после календарных контролей."""
        res = sm.OLS(np.log(views.to_numpy()), sm.add_constant(base)).fit()
        return pd.Series(res.resid, index=dates)

    frame["A"] = attention(frame[articles[0]])
    frame["A_placebo"] = attention(frame[articles[1]])
    rows = []
    for label, col in [
        ("Геомагнитная буря", "A"),
        ("Солнечная вспышка (плацебо-статья)", "A_placebo"),
    ]:
        d = frame.dropna(subset=["pa1"])
        x = sm.add_constant(np.column_stack([d.storm.to_numpy(), d.pa1.to_numpy() / 10]))
        res = sm.OLS(d[col].to_numpy(), x).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
        rows.append(
            {
                "article": label,
                "b_storm": res.params[1],
                "se_storm": res.bse[1],
                "b_forecast_per10": res.params[2],
                "se_forecast": res.bse[2],
            }
        )
    response = pd.DataFrame(rows)
    save_table(response, "attention_response")
    print(response.round(3).to_string())

    # модерация: эффект «ожидания» (прогноз без бури) в верхней трети внимания против остальных
    ctrl = monthly_fe_controls(
        dates,
        calendar_controls(frame),
        tuple(cfg["windows"]["lockdown"]),
        frame[weather].to_numpy(),
    )
    d = frame.assign(off=log_count(series["offline"].n), on=log_count(series["online"].n))
    d["diff"] = d.on - d.off
    keep = d.dropna(subset=["pa1", "A", "off", "temp"]).index
    d = d.loc[keep]
    ctrl_d = ctrl[[dates.get_loc(i) for i in keep]]
    high = (d.A.quantile(fcfg["attention_quantile"]) <= d.A).astype(float).to_numpy()
    f = (d.pa1.to_numpy() >= fcfg["threshold"]).astype(float)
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
