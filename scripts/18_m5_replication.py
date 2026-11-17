"""Репликация H1 на M5 (Walmart, США, 2011–2016): дневные продажи в штуках по штатам и категориям.

Исходник — зеркало M5 на Hugging Face (autogluon/chronos_datasets, m5): data/raw/m5/m5.parquet.
Спецификация: ln Y_t = a + b0 S_t + эффекты «месяц × год» + день недели + праздники США;
погоды нет (в наборе нет координат), поэтому оценка — аналог спецификации (1) без погоды.
Дни с нулевыми продажами (25 декабря, магазины закрыты) исключены.

Результат: reports/results/m5_replication.csv
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from geomag.config import load_config
from geomag.context import daily_kp, read_kp_3hourly
from geomag.inference import (
    block_permutation_distribution,
    fit_hac,
    monthly_fe_controls,
)
from geomag.io import save_table
from geomag.paths import get_paths
from geomag.power import estimate_noise, mde, monte_carlo_null, monte_carlo_p, simulate_power


def daily_units() -> pd.DataFrame:
    """Суточные продажи (шт.): all, штаты (CA, TX, WI) и категории (FOODS, HOBBIES, HOUSEHOLD)."""
    raw = get_paths().raw / "m5" / "m5.parquet"
    df = pd.read_parquet(raw, columns=["timestamp", "target", "cat_id", "state_id"])
    dates = pd.DatetimeIndex(sorted({t for ts in df.timestamp for t in (ts[0], ts[-1])}))
    dates = pd.date_range(dates.min(), dates.max(), freq="D")
    units = np.zeros((len(df), len(dates)))
    for i, (ts, tg) in enumerate(zip(df.timestamp, df.target, strict=True)):
        start = dates.get_loc(pd.Timestamp(ts[0]))  # ряды выровнены по датам, пропуски — нули
        units[i, start : start + len(tg)] = tg
    out = {"all": units.sum(axis=0)}
    for col in ("state_id", "cat_id"):
        for key in sorted(df[col].unique()):
            out[key] = units[(df[col] == key).to_numpy()].sum(axis=0)
    return pd.DataFrame(out, index=dates)


def main() -> None:
    cfg = load_config()
    inf, pw = cfg["inference"], cfg["power"]
    units = daily_units()
    units = units[units["all"] > 0.2 * units["all"].median()]  # закрытые дни
    kp = daily_kp(
        read_kp_3hourly(get_paths().raw / "kp" / "Kp_ap_since_1932.txt"),
        str(units.index.min().date()),
        str(units.index.max().date()),
        cfg["storm"]["kp_threshold"],
        utc_offset_hours=cfg["storm"]["m5_utc_offset_hours"],
    ).reindex(units.index)
    us = holidays.US(years=range(units.index.year.min(), units.index.year.max() + 1))
    holiday = np.array([int(d in us) for d in units.index], dtype=float)
    ctrl = monthly_fe_controls(units.index, holiday, None, None)
    storm = kp.storm.to_numpy(float)
    blocks = units.index.to_period("M")
    effects = [e / 100 for e in pw["effects_pct"]]
    rows = []
    for name in units.columns:
        y = np.log(units[name].to_numpy(float))
        res = fit_hac(y, storm[:, None], ctrl, 14)
        obs, stats = block_permutation_distribution(
            y, storm, ctrl, blocks, 0, inf["n_permutations"], inf["seed"]
        )
        p_perm = (1.0 + np.sum(np.abs(stats) >= abs(obs) * (1 - 1e-12))) / (len(stats) + 1.0)
        noise = estimate_noise(y, storm, ctrl, 14)
        curve = simulate_power(
            storm, ctrl, blocks, noise, effects, 14, n_rep=1000, n_perm=499, seed=inf["seed"]
        )
        null = monte_carlo_null(storm, ctrl, noise, n_rep=pw["n_monte_carlo"], seed=inf["seed"])
        rows.append(
            {
                "outcome": name,
                "n": len(y),
                "storm_days": int(storm.sum()),
                "beta_pct": 100 * float(res.params[1]),
                "se_pct": 100 * float(res.bse[1]),
                "p_hac": float(res.pvalues[1]),
                "p_perm": float(p_perm),
                "p_mc": monte_carlo_p(noise.beta_real, null),
                "rho": noise.rho,
                "mde80_perm_pct": mde(curve.effect_pct, curve.power_perm),
                "size_hac": float(curve.power_hac.iloc[0]),
                "size_perm": float(curve.power_perm.iloc[0]),
            }
        )
    save_table(pd.DataFrame(rows), "m5_replication", decimals=4)


if __name__ == "__main__":
    main()
