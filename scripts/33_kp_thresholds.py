"""Do the conclusions about geomagnetic activity depend on the threshold Kp >= 4?

``Kp >= 4`` is the working definition of a day of elevated geomagnetic activity; the NOAA storm
scale starts at Kp = 5 (G1), G2 is Kp = 6. The main specification of every series is repeated with
the three thresholds. An effect is not estimated for fewer than ``min_event_days`` days.

Consumption: effect of the day, HAC error and the within-month permutation p-value. Attention: views
of the main Wikipedia article, UTC days, with the NOAA forecast in the regression; the forecast
coefficient is reported too, because it must not depend on how the actual activity enters.

Result: reports/results/kp_thresholds.csv
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from geomag.config import load_config, window
from geomag.context import daily_kp, read_kp_3hourly
from geomag.datasets import (
    bank_available,
    bank_panel,
    load_context,
    load_forecasts,
    load_short_series,
    load_wikipedia,
    log_count,
    m5_daily_units,
)
from geomag.forecast import forecast_series
from geomag.inference import (
    block_permutation_test,
    calendar_controls,
    daily_design,
    fit_hac,
    monthly_fe_controls,
)
from geomag.io import keep_previous_rows, save_table
from geomag.paths import get_paths


def main() -> None:
    cfg = load_config()
    inf, storm_cfg = cfg["inference"], cfg["storm"]
    weather = inf["weather_controls"]
    kp3 = read_kp_3hourly(get_paths().raw / "kp" / "Kp_ap_since_1932.txt")

    def kp_max(dates: pd.DatetimeIndex, offset: int) -> np.ndarray:
        days = daily_kp(
            kp3, str(dates.min().date()), str(dates.max().date()), utc_offset_hours=offset
        )
        return days.kp_max.reindex(dates).to_numpy(float)

    local = storm_cfg["utc_offset_hours"]
    cases = []  # outcome, y, Kp max, controls, blocks, HAC lags, extra regressors
    if bank_available():
        _, series, frame = bank_panel(cfg)
        ctrl = monthly_fe_controls(
            frame.index,
            calendar_controls(frame),
            tuple(window(cfg, "lockdown")),
            frame[weather].to_numpy(),
            day_of_month=inf["bank_day_of_month_fe"],
        )
        y = log_count(series["all"].n).to_numpy()
        kp = kp_max(frame.index, local)
        cases.append(("Банк: ln операций", y, kp, ctrl, frame.index, inf["hac_maxlags"]["bank"]))
    short = load_short_series(cfg)
    for source, column, label in (
        ("X5", "receipts", "X5: ln чеков"),
        ("Kion", "hours", "Kion: ln часов"),
    ):
        key = source.lower()
        df = short[source].dropna(subset=weather)
        ctrl = daily_design(df, inf["spline_df"][key], weather)[1]
        y, kp = np.log(df[column]).to_numpy(), kp_max(df.index, local)
        cases.append((label, y, kp, ctrl, df.index, inf["hac_maxlags"][key]))
    units = m5_daily_units()["all"]
    units = units[units > 0.2 * units.median()]  # closed days
    us = holidays.US(years=range(units.index.year.min(), units.index.year.max() + 1))
    ctrl = monthly_fe_controls(
        units.index, np.array([int(d in us) for d in units.index], dtype=float), None, None
    )
    kp = kp_max(units.index, storm_cfg["m5_utc_offset_hours"])
    cases.append(("Walmart: ln продаж", np.log(units).to_numpy(), kp, ctrl, units.index, 14))

    rows = []
    for threshold in storm_cfg["kp_thresholds"]:
        for outcome, y, kp, ctrl, dates, lags in cases:
            storm = (kp >= threshold).astype(float)
            row = {
                "outcome": outcome,
                "kp_threshold": threshold,
                "n": len(y),
                "event_days": int(storm.sum()),
            }
            if storm.sum() >= storm_cfg["min_event_days"]:
                fit = fit_hac(y, storm[:, None], ctrl, lags)
                b, se = 100 * fit.params[1], 100 * fit.bse[1]
                _, p = block_permutation_test(
                    y, storm, ctrl, dates.to_period("M"), 0, inf["n_permutations"], inf["seed"]
                )
                row |= {
                    "beta_pct": b,
                    "se_pct": se,
                    "ci_lo": b - 1.96 * se,
                    "ci_hi": b + 1.96 * se,
                    "p_perm": p,
                }
            rows.append(row)

    dates = pd.date_range(*window(cfg, "attention"))
    ctx = load_context()
    calendar = ctx.reindex(dates)
    base = monthly_fe_controls(dates, calendar_controls(calendar))
    forecast = forecast_series(load_forecasts(), ctx.index, cfg["forecast"]["horizon_days"])
    forecast = forecast.reindex(dates).to_numpy(float) / 10
    views = np.log(load_wikipedia()[cfg["wikipedia"]["articles"][0]].reindex(dates)).to_numpy()
    kp = kp_max(dates, 0)
    ok = np.isfinite(forecast) & np.isfinite(views)
    for threshold in storm_cfg["kp_thresholds"]:
        storm = (kp >= threshold).astype(float)
        fit = fit_hac(views[ok], np.column_stack([storm, forecast])[ok], base[ok], 7)
        b, se = 100 * fit.params[1], 100 * fit.bse[1]
        rows.append(
            {
                "outcome": "Википедия: ln просмотров",
                "kp_threshold": threshold,
                "n": int(ok.sum()),
                "event_days": int(storm[ok].sum()),
                "beta_pct": b,
                "se_pct": se,
                "ci_lo": b - 1.96 * se,
                "ci_hi": b + 1.96 * se,
                "p_perm": np.nan,
                "forecast_pct_per10": 100 * np.expm1(fit.params[2]),
            }
        )
    table = pd.DataFrame(rows)
    if not bank_available():
        table = keep_previous_rows(
            table, "kp_thresholds", lambda d: d.outcome.str.startswith("Банк")
        )
    save_table(table, "kp_thresholds")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
