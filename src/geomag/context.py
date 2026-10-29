"""Экзогенный суточный контекст: геомагнитный Kp, погода и производственный календарь РФ."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import holidays
import pandas as pd

KP_COLUMNS = ["y", "m", "d", "hh", "hhm", "days", "daysm", "Kp", "ap", "D"]


def read_kp_3hourly(path: str | Path) -> pd.DataFrame:
    """Прочитать трёхчасовой ряд Kp/ap GFZ Potsdam (``Kp_ap_since_1932.txt``)."""
    kp = pd.read_csv(path, comment="#", sep=r"\s+", header=None, names=KP_COLUMNS)
    kp["date"] = pd.to_datetime({"year": kp.y, "month": kp.m, "day": kp.d})
    return kp


def daily_kp(
    kp3: pd.DataFrame,
    start: str,
    end: str,
    threshold: float = 4.0,
    threshold_g1: float = 5.0,
) -> pd.DataFrame:
    """Суточные показатели геомагнитной активности и индикаторы бури.

    ``storm`` = суточный максимум Kp >= ``threshold``; ``storm_g1`` — то же для порога G1.
    """
    kp = kp3[(kp3.date >= start) & (kp3.date <= end)]
    grp = kp.groupby("date")
    out = pd.DataFrame({"kp_max": grp.Kp.max(), "kp_avg": grp.Kp.mean(), "ap_daily": grp.ap.mean()})
    out["storm"] = (out.kp_max >= threshold).astype(int)
    out["storm_g1"] = (out.kp_max >= threshold_g1).astype(int)
    return out


def read_weather(
    weather_dir: str | Path,
    cities: Iterable[str],
    variables: Mapping[str, str],
) -> pd.DataFrame:
    """Среднее по городам суточных значений Open-Meteo.

    ``variables`` отображает короткое имя в поле Open-Meteo, например
    ``{"temp": "temperature_2m_mean"}``. Файлы ожидаются как ``<weather_dir>/<city>.json``.
    """
    frames = []
    for city in cities:
        path = Path(weather_dir) / f"{city}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"нет файла погоды {path}; запустите scripts/00_download_data.py"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "daily" not in payload:
            raise ValueError(f"{path}: ответ Open-Meteo без поля 'daily' ({payload})")
        frames.append(pd.DataFrame(payload["daily"]))
    mean = pd.concat(frames).groupby("time").mean(numeric_only=True)
    mean.index = pd.to_datetime(mean.index)
    mean = mean[list(variables.values())]
    mean.columns = list(variables.keys())
    return mean


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Праздники РФ (пакет ``holidays``), день недели и выходной."""
    years = range(int(index.year.min()), int(index.year.max()) + 1)
    ru = holidays.Russia(years=years)
    out = pd.DataFrame(index=index)
    out["holiday"] = [int(d in ru) for d in index]
    out["dow"] = index.dayofweek
    out["weekend"] = (out.dow >= 5).astype(int)
    return out


def build_context(
    kp3: pd.DataFrame,
    weather: pd.DataFrame,
    start: str,
    end: str,
    threshold: float = 4.0,
    threshold_g1: float = 5.0,
) -> pd.DataFrame:
    """Собрать суточный контекст: Kp, погода, календарь."""
    ctx = daily_kp(kp3, start, end, threshold, threshold_g1).join(weather)
    ctx["precip_pos"] = (ctx.precip > 1).astype(int)
    ctx = ctx.join(calendar_features(ctx.index))
    ctx.index.name = "date"
    return ctx
